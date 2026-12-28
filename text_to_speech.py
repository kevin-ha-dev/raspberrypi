import subprocess
import sys
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

from piper import PiperVoice


class TextToSpeech:
    def __init__(self, model_path: str) -> None:
        self._voice: PiperVoice = PiperVoice.load(model_path)

    def speak(self, text: str) -> None:
        with TemporaryDirectory() as directory:
            path: Path = Path(directory) / "response.wav"

            with wave.open(str(path), "wb") as audio:
                self._voice.synthesize_wav(text, audio)

            player: list[str] = (
                ["afplay", str(path)]
                if sys.platform == "darwin"
                else ["aplay", str(path)]
            )

            subprocess.run(
                player,
                check=True
            )
