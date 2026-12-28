import re
import subprocess
import sys
import time
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import sounddevice as sd
from piper import PiperVoice

from audio_utils import resample_int16, reset_audio, soften_playback


class TextToSpeech:
    def __init__(self, model_path: str) -> None:
        self._voice: PiperVoice = PiperVoice.load(model_path)
        self._device: int | None = self._output_device()
        device_info = (
            sd.query_devices(self._device)
            if self._device is not None
            else sd.query_devices(kind="output")
        )
        self._channels: int = 1 if int(device_info["max_output_channels"]) == 1 else 2
        self._sample_rate: int = self._output_sample_rate(device_info)
        print(
            f"Speaker: {device_info['name']} "
            f"({self._sample_rate} Hz, {self._channels} ch)"
        )

        if sys.platform != "darwin":
            self._unmute_linux_outputs()

    def speak(self, text: str) -> None:
        with TemporaryDirectory() as directory:
            source_path: Path = Path(directory) / "response.wav"
            play_path: Path = Path(directory) / "play.wav"

            with wave.open(str(source_path), "wb") as audio:
                self._voice.synthesize_wav(text, audio)

            samples, source_rate = self._read_wav(source_path)
            samples = soften_playback(samples, source_rate)
            playback = self._match_channels(samples)
            self._write_wav(play_path, playback, source_rate)
            duration: float = samples.shape[0] / float(source_rate)

            print("Speaking...")
            started: float = time.monotonic()

            try:
                if sys.platform == "darwin":
                    self._play_macos(play_path, playback)
                else:
                    self._play_linux(play_path, playback)
            finally:
                elapsed: float = time.monotonic() - started
                remaining: float = duration - elapsed
                if remaining > 0:
                    time.sleep(remaining)
                reset_audio()
                time.sleep(0.35)

    def _play_macos(self, path: Path, playback: np.ndarray) -> None:
        if self._device is not None:
            self._play_with_sounddevice(playback)
            return

        result = subprocess.run(
            ["afplay", str(path)],
            check=False,
            capture_output=True,
            text=True
        )

        if result.returncode == 0:
            return

        self._play_with_sounddevice(playback)

    def _play_linux(self, path: Path, playback: np.ndarray) -> None:
        commands: list[list[str]] = []
        usb_device: str | None = self._linux_usb_playback_device()

        if usb_device is not None:
            commands.append(["aplay", "-D", usb_device, str(path)])

        commands.append(["pw-play", str(path)])
        commands.append(["aplay", str(path)])

        errors: list[str] = []

        for command in commands:
            result = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True
            )

            if result.returncode == 0:
                return

            detail: str = (result.stderr or result.stdout or "").strip()
            errors.append(
                f"{' '.join(command)} -> {detail or result.returncode}"
            )

        try:
            self._play_with_sounddevice(playback)
            return
        except Exception as error:
            errors.append(f"sounddevice -> {error}")

        raise RuntimeError(
            "Could not play audio through the speaker.\n"
            + "\n".join(errors)
        )

    def _prepare_playback(
        self,
        samples: np.ndarray,
        source_rate: int
    ) -> np.ndarray:
        resampled = resample_int16(
            samples,
            source_rate,
            self._sample_rate
        )
        return self._match_channels(resampled)

    def _play_with_sounddevice(self, playback: np.ndarray) -> None:
        playback_rate = self._sample_rate
        prepared = playback

        try:
            sd.check_output_settings(
                device=self._device,
                channels=self._channels,
                dtype="int16",
                samplerate=22050
            )
            playback_rate = 22050
        except Exception:
            mono = playback if playback.ndim == 1 else playback[:, 0]
            prepared = self._match_channels(
                resample_int16(mono, 22050, self._sample_rate)
            )

        sd.play(
            prepared,
            samplerate=playback_rate,
            device=self._device
        )
        sd.wait()

    def _read_wav(self, path: Path) -> tuple[np.ndarray, int]:
        with wave.open(str(path), "rb") as audio:
            sample_rate: int = audio.getframerate()
            channels: int = audio.getnchannels()
            frames: bytes = audio.readframes(audio.getnframes())

        samples = np.frombuffer(frames, dtype=np.int16)

        if channels > 1:
            samples = samples.reshape(-1, channels)[:, 0]

        return samples, sample_rate

    def _write_wav(
        self,
        path: Path,
        samples: np.ndarray,
        sample_rate: int
    ) -> None:
        channels: int = 1 if samples.ndim == 1 else samples.shape[1]

        with wave.open(str(path), "wb") as audio:
            audio.setnchannels(channels)
            audio.setsampwidth(2)
            audio.setframerate(sample_rate)
            audio.writeframes(
                np.ascontiguousarray(samples, dtype=np.int16).tobytes()
            )

    def _match_channels(self, samples: np.ndarray) -> np.ndarray:
        if self._channels == 1:
            return samples

        return np.ascontiguousarray(np.column_stack((samples, samples)))

    def _output_sample_rate(self, device_info: dict) -> int:
        candidate_rates = [
            int(device_info["default_samplerate"]),
            48000,
            44100,
            22050,
            16000
        ]

        for rate in candidate_rates:
            try:
                sd.check_output_settings(
                    device=self._device,
                    channels=self._channels,
                    dtype="int16",
                    samplerate=rate
                )
                return rate
            except Exception:
                continue

        return int(device_info["default_samplerate"])

    def _output_device(self) -> int | None:
        devices = sd.query_devices()
        usb_output_only: int | None = None
        usb_any: int | None = None

        for index, device in enumerate(devices):
            if device["max_output_channels"] <= 0:
                continue

            name: str = str(device["name"]).lower()

            if "usb" not in name:
                continue

            if usb_any is None:
                usb_any = index

            if device["max_input_channels"] == 0 and usb_output_only is None:
                usb_output_only = index

        if usb_output_only is not None:
            return usb_output_only

        return usb_any

    def _linux_usb_playback_device(self) -> str | None:
        result = subprocess.run(
            ["aplay", "-l"],
            check=False,
            capture_output=True,
            text=True
        )

        if result.returncode != 0:
            return None

        fallback_device: str | None = None

        for line in result.stdout.splitlines():
            match = re.search(
                r"card (\d+): .*\[(.*)\], device (\d+):",
                line
            )

            if match is None:
                continue

            card, name, device = match.groups()
            label: str = f"{name} {line}".lower()
            playback: str = f"plughw:{card},{device}"

            if "usb" in label:
                return playback

            if not any(
                token in label
                for token in ("hdmi", "vc4", "headphone", "bcm2835")
            ):
                fallback_device = playback

        return fallback_device

    def _unmute_linux_outputs(self) -> None:
        result = subprocess.run(
            ["aplay", "-l"],
            check=False,
            capture_output=True,
            text=True
        )

        if result.returncode != 0:
            return

        cards: set[str] = set()

        for line in result.stdout.splitlines():
            match = re.search(r"card (\d+):", line)
            if match is not None:
                cards.add(match.group(1))

        for card in cards:
            for control in ("PCM", "Speaker", "Master", "Headphone"):
                subprocess.run(
                    ["amixer", "-c", card, "sset", control, "100%", "unmute"],
                    check=False,
                    capture_output=True,
                    text=True
                )
