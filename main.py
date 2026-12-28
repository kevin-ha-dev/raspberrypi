from assistant import Assistant
from speech_to_text import SpeechToText
from text_to_speech import TextToSpeech
from ollama_client import OllamaClient


def main() -> None:
    listener = SpeechToText("vosk-model-small-en-us-0.15")
    speaker = TextToSpeech("en_US-lessac-medium.onnx")
    ai = OllamaClient("qwen3:1.7b")

    assistant = Assistant(listener, ai, speaker)

    assistant.run()


if __name__ == "__main__":
    main()
