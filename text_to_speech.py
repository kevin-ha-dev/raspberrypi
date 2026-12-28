import re
import subprocess
import sys
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import sounddevice as sd
from piper import PiperVoice


class TextToSpeech:
    def __init__(self, model_path: str) -> None:
        self._voice: PiperVoice = PiperVoice.load(model_path)
        self._device: int | None = self._output_device()
        device_name = (
            sd.query_devices(self._device)["name"]
            if self._device is not None
            else "default output"
        )
        print(f"Speaker: {device_name}")

        if sys.platform != "darwin":
            self._unmute_linux_outputs()

    def speak(self, text: str) -> None:
        with TemporaryDirectory() as directory:
            path: Path = Path(directory) / "response.wav"

            with wave.open(str(path), "wb") as audio:
                self._voice.synthesize_wav(text, audio)

            try:
                self._play_with_sounddevice(path)
            except Exception as sounddevice_error:
                self._play_with_system_player(path, sounddevice_error)

    def _play_with_sounddevice(self, path: Path) -> None:
        with wave.open(str(path), "rb") as audio:
            sample_rate: int = audio.getframerate()
            channels: int = audio.getnchannels()
            frames: bytes = audio.readframes(audio.getnframes())

        samples = np.frombuffer(frames, dtype=np.int16)

        if channels > 1:
            samples = samples.reshape(-1, channels)

        sd.play(
            samples,
            samplerate=sample_rate,
            device=self._device
        )
        sd.wait()

    def _play_with_system_player(
        self,
        path: Path,
        sounddevice_error: Exception
    ) -> None:
        commands: list[list[str]] = []

        if sys.platform == "darwin":
            commands.append(["afplay", str(path)])
        else:
            usb_device: str | None = self._linux_usb_playback_device()
            if usb_device is not None:
                commands.append(["aplay", "-D", usb_device, str(path)])
            commands.append(["aplay", str(path)])

        errors: list[str] = [f"sounddevice -> {sounddevice_error}"]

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

        raise RuntimeError(
            "Could not play audio through the speaker.\n"
            + "\n".join(errors)
        )

    def _output_device(self) -> int | None:
        devices = sd.query_devices()
        fallback_index: int | None = None

        for index, device in enumerate(devices):
            if device["max_output_channels"] <= 0:
                continue

            name: str = str(device["name"]).lower()

            if "usb" in name:
                return index

            if fallback_index is None and not any(
                token in name
                for token in (
                    "hdmi",
                    "vc4",
                    "headphone",
                    "bcm2835",
                    "macbook",
                    "iphone"
                )
            ):
                fallback_index = index

        return fallback_index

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
