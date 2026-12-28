#!/usr/bin/env bash
# Install everything needed to run the voice assistant on Raspberry Pi OS 64-bit.
# Usage: bash install.sh

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

VOSK_MODEL="vosk-model-small-en-us-0.15"
VOSK_ZIP="${VOSK_MODEL}.zip"
VOSK_URL="https://alphacephei.com/vosk/models/${VOSK_ZIP}"
PIPER_VOICE="en_US-lessac-medium"
OLLAMA_MODEL="qwen3:1.7b"

if [[ "${EUID}" -eq 0 ]]; then
    echo "Run this script as your normal user, not with sudo."
    echo "It will ask for sudo only when installing system packages."
    exit 1
fi

if [[ "$(uname -s)" != "Linux" ]]; then
    echo "This installer is for Raspberry Pi OS 64-bit."
    exit 1
fi

ARCH="$(uname -m)"
if [[ "$ARCH" != "aarch64" && "$ARCH" != "arm64" ]]; then
    echo "Expected a 64-bit ARM Raspberry Pi, found architecture: ${ARCH}"
    exit 1
fi

echo "==> Installing system packages"
sudo apt update
sudo apt install -y python3-venv libportaudio2 alsa-utils unzip curl wget

echo "==> Creating virtual environment"
python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt

echo "==> Installing Ollama"
if ! command -v ollama >/dev/null 2>&1; then
    curl -fsSL https://ollama.com/install.sh | sh
fi

echo "==> Starting Ollama"
if command -v systemctl >/dev/null 2>&1; then
    sudo systemctl enable --now ollama >/dev/null 2>&1 || true
fi

if ! curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
    nohup ollama serve >/tmp/ollama-serve.log 2>&1 &
fi

for _ in $(seq 1 30); do
    if curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
        break
    fi
    sleep 1
done

if ! curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
    echo "Ollama did not start. Check /tmp/ollama-serve.log or run: ollama serve"
    exit 1
fi

echo "==> Downloading AI model ${OLLAMA_MODEL}"
ollama pull "$OLLAMA_MODEL"

echo "==> Downloading speech recognition model"
if [[ ! -d "$VOSK_MODEL" ]]; then
    wget -O "$VOSK_ZIP" "$VOSK_URL"
    unzip -o "$VOSK_ZIP"
    rm -f "$VOSK_ZIP"
fi

echo "==> Downloading speaker voice"
if [[ ! -f "${PIPER_VOICE}.onnx" || ! -f "${PIPER_VOICE}.onnx.json" ]]; then
    python -m piper.download_voices "$PIPER_VOICE"
fi

echo
echo "Install complete."
echo "Run the assistant with:"
echo "  source .venv/bin/activate"
echo "  python3 main.py"
echo
echo "Say goodbye to exit."
