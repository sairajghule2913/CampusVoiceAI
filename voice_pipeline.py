import math
import time

import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel
from scipy.signal import resample_poly

from llm import generate_answer
from rag import retrieve
from tts import text_to_speech

_whisper_model = None
TARGET_SAMPLE_RATE = 16000


def get_whisper_model():
    """Lazily load and cache the Whisper model so app startup stays fast."""
    global _whisper_model
    if _whisper_model is None:
        print("Loading Whisper model...")
        _whisper_model = WhisperModel(
            "tiny",
            device="cpu",
            compute_type="int8",
        )
        print("Whisper loaded.")
    return _whisper_model


def _load_audio_16k(audio_file):
    """Decode audio via soundfile to 16 kHz mono float32 to avoid PyAV ABI mismatches."""
    audio, sample_rate = sf.read(audio_file, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if sample_rate != TARGET_SAMPLE_RATE:
        divisor = math.gcd(int(sample_rate), TARGET_SAMPLE_RATE)
        up = TARGET_SAMPLE_RATE // divisor
        down = int(sample_rate) // divisor
        audio = resample_poly(audio, up, down).astype(np.float32)
    return audio


def transcribe_audio(audio_file):
    model = get_whisper_model()
    try:
        audio_input = _load_audio_16k(audio_file)
    except Exception:
        audio_input = audio_file

    segments, _ = model.transcribe(audio_input)

    text = " ".join(
        segment.text.strip()
        for segment in segments
    )

    return text.strip()


def build_context(results):
    return "\n\n".join(
        result["text"]
        for result in results
    )


def answer_question(question):
    """Run RAG retrieval, LLM generation, and TTS for a text question."""
    print("\n🔎 Searching FAQ...")
    results = retrieve(question)
    context = build_context(results)

    print("\n🧠 Generating answer...")
    answer = generate_answer(question, context)
    print(f"Answer: {answer}")

    print("\n🔊 Generating voice...")
    timestamp = int(time.time() * 1000)
    output_filename = f"answer_{timestamp}.wav"
    audio_output = text_to_speech(answer, output_filename)
    print(f"Audio generated: {audio_output}")

    return question, answer, audio_output, results


def process_voice(audio_file):
    print("\n🎤 Transcribing...")
    question = transcribe_audio(audio_file)

    if not question:
        return None, None, None, []

    print(f"Question: {question}")
    return answer_question(question)
