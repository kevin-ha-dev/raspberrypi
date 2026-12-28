import json

import sounddevice as sd
from vosk import KaldiRecognizer, Model


class SpeechToText:
    def __init__(self, model_path: str) -> None:
        self._model: Model = Model(model_path)
        self._device: int | None = self._usb_input_device()
        device_info = (
            sd.query_devices(self._device)
            if self._device is not None
            else sd.query_devices(kind="input")
        )
        self._sample_rate: int = int(device_info["default_samplerate"])
        print(f"Microphone: {device_info['name']}")

    def listen(self) -> str:
        recognizer = KaldiRecognizer(
            self._model,
            self._sample_rate
        )

        print("Listening...")

        with sd.RawInputStream(
            samplerate=self._sample_rate,
            channels=1,
            dtype="int16",
            device=self._device
        ) as stream:

            while True:
                data, overflowed = stream.read(4000)

                if overflowed:
                    continue

                if recognizer.AcceptWaveform(bytes(data)):
                    result: dict[str, str] = json.loads(
                        recognizer.Result()
                    )
                    text: str = result.get("text", "").strip()

                    if text:
                        return text

    def _usb_input_device(self) -> int | None:
        devices = sd.query_devices()

        fallback_index: int | None = None

        for index, device in enumerate(devices):
            if device["max_input_channels"] <= 0:
                continue

            name: str = str(device["name"]).lower()

            if "usb" in name:
                return index

            if fallback_index is None and not any(
                token in name
                for token in ("macbook", "iphone", "bcm2835")
            ):
                fallback_index = index

        return fallback_index
