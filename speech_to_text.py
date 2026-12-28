import json

import sounddevice as sd
from vosk import KaldiRecognizer, Model


class SpeechToText:
    def __init__(self, model_path: str) -> None:
        self._model: Model = Model(model_path)
        self._sample_rate: int = int(
            sd.query_devices(kind="input")["default_samplerate"]
        )

    def listen(self) -> str:
        recognizer = KaldiRecognizer(
            self._model,
            self._sample_rate
        )

        print("Listening...")

        with sd.RawInputStream(
            samplerate=self._sample_rate,
            channels=1,
            dtype="int16"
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
