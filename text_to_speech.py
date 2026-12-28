import re
import shutil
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

            self._play(path)

    def _play(self, path: Path) -> None:
        errors: list[str] = []

        for command in self._playback_commands(path):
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

    def _playback_commands(self, path: Path) -> list[list[str]]:
        if sys.platform == "darwin":
            return [["afplay", str(path)]]

        commands: list[list[str]] = []
        usb_device: str | None = self._linux_usb_playback_device()

        if usb_device is not None:
            commands.append(["aplay", "-D", usb_device, str(path)])

        if shutil.which("pw-play") is not None:
            commands.append(["pw-play", str(path)])

        commands.append(["aplay", str(path)])
        return commands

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
