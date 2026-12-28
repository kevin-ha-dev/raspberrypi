from speech_to_text import SpeechToText
from text_to_speech import TextToSpeech
from ollama_client import OllamaClient


class Assistant:
    def __init__(
        self,
        listener: SpeechToText,
        ai: OllamaClient,
        speaker: TextToSpeech
    ) -> None:
        self._listener: SpeechToText = listener
        self._ai: OllamaClient = ai
        self._speaker: TextToSpeech = speaker

    def run(self) -> None:
        while True:
            try:
                user_input: str = self._listener.listen()

                print(f"You: {user_input}")

                if user_input.lower() == "goodbye":
                    self._speaker.speak("Go. The world will be mine soon enough.")
                    break

                response: str = self._ai.generate_response(
                    user_input
                )

                print(f"AI: {response}")

                if response.strip():
                    self._speaker.speak(response)
                    print("Finished speaking.")
            except KeyboardInterrupt:
                raise
            except Exception as error:
                print(f"Error: {error}")
                print("Listening again...")
