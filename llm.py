import os
import requests
from dotenv import load_dotenv

load_dotenv()

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
GEMINI_FALLBACK_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
]
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


def _get_config(key, default=None):
    """Read configuration from environment variables or Streamlit secrets."""
    value = os.getenv(key)
    if value:
        return value.strip()

    try:
        import streamlit as st

        if key in st.secrets:
            secret_val = st.secrets[key]
            if secret_val:
                return str(secret_val).strip()
    except Exception:
        pass

    return default


def get_active_llm_provider():
    """Return the name of the active LLM backend."""
    if _get_config("GEMINI_API_KEY") or _get_config("GOOGLE_API_KEY"):
        return "Gemini API"
    if _get_config("GROQ_API_KEY"):
        return "Groq API"
    return "Ollama (Local)"


def _build_prompt(question, context):
    return f"""
You are Campus Voice AI, a helpful college FAQ assistant.

Answer the user's question using ONLY the information
provided in the FAQ context below.

IMPORTANT RULES:
- Do not invent or guess information.
- Do not add college policies that are not in the context.
- If the context does not answer the question, clearly say
  that the information was not found in the knowledge base.
- Keep the answer concise and conversational because it will
  eventually be spoken aloud.
- Do not mention "context", "retrieval", or "RAG" to the user.

FAQ CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
""".strip()


def _is_transient_api_error(exc):
    msg = str(exc).lower()
    return any(
        token in msg
        for token in ("503", "429", "service_unavailable", "high demand", "overloaded", "rate")
    )


def _generate_with_gemini(prompt, api_key):
    from google import genai
    from google.genai import types

    configured_model = _get_config("GEMINI_MODEL", GEMINI_MODEL)
    candidate_models = list(dict.fromkeys([configured_model, *GEMINI_FALLBACK_MODELS]))

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=25000,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )

    last_error = None
    for model in candidate_models:
        try:
            interaction = client.interactions.create(
                model=model,
                input=prompt,
                store=False,
            )
            if not interaction.output_text:
                raise RuntimeError(f"Gemini model {model} returned an empty response.")
            return interaction.output_text.strip()
        except Exception as exc:
            last_error = exc
            if _is_transient_api_error(exc):
                continue
            raise

    raise last_error


def _generate_with_groq(prompt, api_key):
    model = _get_config("GROQ_MODEL", GROQ_MODEL)
    response = requests.post(
        GROQ_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
        },
        timeout=60,
    )
    response.raise_for_status()
    data = response.json()
    return data["choices"][0]["message"]["content"].strip()


def _generate_with_ollama(prompt):
    ollama_url = _get_config("OLLAMA_URL", OLLAMA_URL)
    ollama_model = _get_config("OLLAMA_MODEL", OLLAMA_MODEL)
    response = requests.post(
        ollama_url,
        json={
            "model": ollama_model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.2},
        },
        timeout=120,
    )
    response.raise_for_status()
    data = response.json()
    return data["response"].strip()


def generate_answer(question, context):
    """
    Generate an answer using only the retrieved FAQ context.
    Uses Gemini API or Groq API when configured, falling back to local Ollama.
    """
    if not context:
        return (
            "I couldn't find information about that in the "
            "available college knowledge base."
        )

    prompt = _build_prompt(question, context)

    gemini_key = _get_config("GEMINI_API_KEY") or _get_config("GOOGLE_API_KEY")
    groq_key = _get_config("GROQ_API_KEY")

    if gemini_key:
        try:
            return _generate_with_gemini(prompt, gemini_key)
        except Exception:
            if groq_key:
                return _generate_with_groq(prompt, groq_key)
            raise

    if groq_key:
        return _generate_with_groq(prompt, groq_key)

    return _generate_with_ollama(prompt)
