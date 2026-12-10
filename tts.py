import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
VOICE = "en_US-lessac-medium"
MODEL_DIR = BASE_DIR / "models" / "piper"
OUTPUT_DIR = BASE_DIR / "audio"
OUTPUT_DIR.mkdir(exist_ok=True)


def _ensure_piper_voice():
    """Download the Piper voice model if it is not already cached locally."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    onnx_path = MODEL_DIR / f"{VOICE}.onnx"
    config_path = MODEL_DIR / f"{VOICE}.onnx.json"

    if not onnx_path.exists() or not config_path.exists():
        subprocess.run(
            [
                sys.executable,
                "-m",
                "piper.download_voices",
                "--download-dir",
                str(MODEL_DIR),
                VOICE,
            ],
            check=True,
        )

    return onnx_path


def text_to_speech(text, output_file="answer.wav"):
    """Convert text to speech using Piper TTS, falling back to gTTS if unavailable."""
    output_path = OUTPUT_DIR / output_file

    try:
        onnx_path = _ensure_piper_voice()
        subprocess.run(
            [
                sys.executable,
                "-m",
                "piper",
                "-m",
                str(onnx_path),
                "-f",
                str(output_path),
                "--data-dir",
                str(MODEL_DIR),
            ],
            input=text,
            text=True,
            encoding="utf-8",
            check=True,
        )
        return output_path
    except Exception:
        from gtts import gTTS

        fallback_path = output_path.with_suffix(".mp3")
        gTTS(text=text, lang="en").save(str(fallback_path))
        return fallback_path


if __name__ == "__main__":
    text = input("Enter text to speak: ")

    output = text_to_speech(text)

    print(f"\nAudio generated: {output}")
