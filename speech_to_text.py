import json
import re
import subprocess
import sys

import numpy as np
import sounddevice as sd
from vosk import KaldiRecognizer, Model

from audio_utils import boost_if_quiet, resample_int16, reset_audio, to_mono


class SpeechToText:
    def __init__(self, model_path: str) -> None:
        self._model: Model = Model(model_path)
        self._device: int | None = self._usb_input_device()
        device_info = (
            sd.query_devices(self._device)
            if self._device is not None
            else sd.query_devices(kind="input")
        )
        self._channels: int = 1 if int(device_info["max_input_channels"]) == 1 else 2
        self._sample_rate: int = self._input_sample_rate(device_info)
        self._vosk_rate: int = 16000
        print(
            f"Microphone: {device_info['name']} "
            f"({self._sample_rate} Hz, {self._channels} ch)"
        )

        if sys.platform != "darwin":
            self._unmute_linux_inputs()

    def listen(self) -> str:
        last_error: Exception | None = None

        for attempt in range(3):
            try:
                return self._listen_once()
            except Exception as error:
                last_error = error
                print(f"Microphone error: {error}")
                reset_audio()
                self._refresh_input_device()

        raise RuntimeError(f"Microphone failed after retries: {last_error}")

    def _listen_once(self) -> str:
        recognizer = KaldiRecognizer(
            self._model,
            self._vosk_rate
        )

        print("Listening...")

        with sd.RawInputStream(
            samplerate=self._sample_rate,
            channels=self._channels,
            dtype="int16",
            device=self._device,
            blocksize=4000
        ) as stream:

            while True:
                data, overflowed = stream.read(4000)

                if overflowed:
                    continue

                samples = np.frombuffer(bytes(data), dtype=np.int16)
                samples = to_mono(samples, self._channels)
                samples = resample_int16(
                    samples,
                    self._sample_rate,
                    self._vosk_rate
                )
                samples = boost_if_quiet(samples)

                if recognizer.AcceptWaveform(samples.tobytes()):
                    result: dict[str, str] = json.loads(
                        recognizer.Result()
                    )
                    text: str = result.get("text", "").strip()

                    if text:
                        return text

    def _refresh_input_device(self) -> None:
        self._device = self._usb_input_device()
        device_info = (
            sd.query_devices(self._device)
            if self._device is not None
            else sd.query_devices(kind="input")
        )
        self._channels = 1 if int(device_info["max_input_channels"]) == 1 else 2
        self._sample_rate = self._input_sample_rate(device_info)

    def _input_sample_rate(self, device_info: dict) -> int:
        candidate_rates = [
            16000,
            int(device_info["default_samplerate"]),
            48000,
            44100
        ]

        for rate in candidate_rates:
            try:
                sd.check_input_settings(
                    device=self._device,
                    channels=self._channels,
                    dtype="int16",
                    samplerate=rate
                )
                return rate
            except Exception:
                continue

        return int(device_info["default_samplerate"])

    def _usb_input_device(self) -> int | None:
        devices = sd.query_devices()
        usb_input_only: int | None = None
        usb_any: int | None = None

        for index, device in enumerate(devices):
            if device["max_input_channels"] <= 0:
                continue

            name: str = str(device["name"]).lower()

            if "usb" not in name:
                continue

            if usb_any is None:
                usb_any = index

            if device["max_output_channels"] == 0 and usb_input_only is None:
                usb_input_only = index

        if usb_input_only is not None:
            return usb_input_only

        return usb_any

    def _unmute_linux_inputs(self) -> None:
        result = subprocess.run(
            ["arecord", "-l"],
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
            for control in ("Mic", "Capture", "PCM", "Digital"):
                subprocess.run(
                    [
                        "amixer",
                        "-c",
                        card,
                        "sset",
                        control,
                        "100%",
                        "unmute"
                    ],
                    check=False,
                    capture_output=True,
                    text=True
                )
