import requests


class OllamaClient:
    def __init__(self, model: str) -> None:
        self._model: str = model
        self._url: str = "http://localhost:11434/api/chat"

    def generate_response(self, prompt: str) -> str:
        response: requests.Response = requests.post(
            self._url,
            json={
                "model": self._model,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a friendly voice assistant. "
                            "Respond in one or two short sentences. "
                            "Avoid markdown and special symbols."
                        )
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                "stream": False,
                "think": False,
                "options": {
                    "num_predict": 80
                }
            },
            timeout=120
        )

        response.raise_for_status()

        return str(response.json()["message"]["content"])
