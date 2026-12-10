import tempfile
from pathlib import Path

import streamlit as st

from llm import get_active_llm_provider
from voice_pipeline import answer_question, process_voice


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Campus Voice AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# SESSION STATE
# =========================================================

if "conversation" not in st.session_state:
    st.session_state.conversation = []

if "question_count" not in st.session_state:
    st.session_state.question_count = 0


def get_confidence(results):
    if not results:
        return "🔴 No Match", 0.0

    scores = [float(result.get("score", 0)) for result in results]
    best_score = max(scores)

    if best_score >= 0.50:
        return "🟢 High Confidence", best_score
    elif best_score >= 0.30:
        return "🟡 Moderate Confidence", best_score
    else:
        return "🔴 Low Confidence", best_score


# =========================================================
# STYLING
# =========================================================

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }

        [data-testid="stSidebar"] {
            border-right: 1px solid #ddd;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# SIDEBAR
# =========================================================

llm_provider = get_active_llm_provider()

with st.sidebar:
    st.title("🎓 Campus Portal")
    st.caption("AI Student Helpdesk")

    st.divider()

    st.subheader("📚 FAQ Topics")

    st.write("• General Information")
    st.write("• Admissions")
    st.write("• Examination")
    st.write("• Attendance")
    st.write("• Certificates")
    st.write("• Library")
    st.write("• Student Support")

    st.divider()

    st.subheader("⚙️ AI Pipeline")

    st.write("🎤 Speech-to-Text (Faster-Whisper)")
    st.write("🔎 FAQ Retrieval (TF-IDF RAG)")
    st.write(f"🧠 LLM ({llm_provider})")
    st.write("🔊 Text-to-Speech (Piper)")

    st.divider()

    if llm_provider == "Ollama (Local)":
        st.info(
            "Using local Ollama. For cloud hosting, add "
            "`GEMINI_API_KEY` or `GROQ_API_KEY` in Streamlit Secrets."
        )
    else:
        st.success(f"🟢 AI Assistant Online ({llm_provider})")

    st.caption(f"Whisper + RAG + {llm_provider} + Piper")


# =========================================================
# HEADER
# =========================================================

st.title("🎓 Campus Voice AI")

st.subheader("Your AI-powered college helpdesk")

st.success(
    "Ask college-related questions using your voice or text. "
    "The assistant searches the college knowledge base "
    "and gives a grounded spoken answer."
)


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def _handle_error(e):
    error_message = str(e).lower()

    if (
        "connection" in error_message
        or "11434" in error_message
        or "ollama" in error_message
        or "api_key" in error_message
        or "unauthorized" in error_message
        or "401" in error_message
        or "403" in error_message
    ):
        st.error(
            "🧠 **AI model is unavailable.**\n\n"
            "If running in the cloud, please set `GEMINI_API_KEY` or `GROQ_API_KEY` "
            "in Streamlit Secrets. If running locally, make sure Ollama is running "
            "with `llama3.2:3b`."
        )
    elif (
        "503" in error_message
        or "429" in error_message
        or "service_unavailable" in error_message
        or "high demand" in error_message
    ):
        st.warning(
            "⏳ **The AI service is temporarily busy.**\n\n"
            "Please wait a few seconds and try asking your question again."
        )
    elif (
        "whisper" in error_message
        or "audio" in error_message
        or "ffmpeg" in error_message
    ):
        st.error(
            "🎤 **Audio processing failed.**\n\n"
            "Please record your question again and "
            "make sure your microphone is working."
        )
    elif (
        "piper" in error_message
        or "tts" in error_message
        or ".wav" in error_message
    ):
        st.error(
            "🔊 **Voice generation failed.**\n\n"
            "The text answer may still be available, "
            "but the spoken response could not be generated."
        )
    else:
        st.error(
            "❌ **Something went wrong.**\n\n"
            "Please try asking your question again."
        )

    with st.expander("🔧 Technical details"):
        st.code(str(e))


def _save_turn(question, answer, audio_output, results):
    st.session_state.conversation.append(
        {
            "question": question,
            "answer": answer,
            "audio": str(audio_output) if audio_output else None,
            "results": results,
        }
    )
    st.session_state.question_count += 1
    st.rerun()


def process_recording(audio):
    temp_audio = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_file:
            temp_file.write(audio.getvalue())
            temp_audio = temp_file.name

        question, answer, audio_output, results = process_voice(temp_audio)

        if not question:
            st.warning(
                "🎤 I couldn't understand the recording. "
                "Please speak clearly and try again."
            )
            return

        if not answer:
            st.warning(
                "🤖 I couldn't generate an answer. "
                "Please try asking the question again."
            )
            return

        _save_turn(question, answer, audio_output, results)

    except Exception as e:
        _handle_error(e)

    finally:
        if temp_audio:
            try:
                Path(temp_audio).unlink(missing_ok=True)
            except Exception:
                pass


def process_text_question(question_text):
    cleaned = question_text.strip()
    if not cleaned:
        return

    try:
        question, answer, audio_output, results = answer_question(cleaned)

        if not answer:
            st.warning(
                "🤖 I couldn't generate an answer. "
                "Please try asking the question again."
            )
            return

        _save_turn(question, answer, audio_output, results)

    except Exception as e:
        _handle_error(e)


def _render_question_inputs(suffix):
    audio = st.audio_input(
        "🎤 Record your question",
        key=f"recorder_{suffix}",
    )

    if audio:
        st.audio(audio)

        send = st.button(
            "➡️ Send Question",
            key=f"send_{suffix}",
            type="primary",
            use_container_width=True,
        )

        if send:
            with st.spinner("🎤 Understanding your voice..."):
                process_recording(audio)

    with st.form(f"text_form_{suffix}", clear_on_submit=True):
        typed_question = st.text_input(
            "⌨️ Or type your question",
            placeholder="e.g., What are the college working hours?",
        )
        submitted = st.form_submit_button("Ask Question")
        if submitted and typed_question.strip():
            with st.spinner("🔎 Searching FAQ & generating answer..."):
                process_text_question(typed_question)


# =========================================================
# WELCOME SCREEN
# =========================================================

if not st.session_state.conversation:
    st.info(
        "👋 Welcome! Record your question below and click "
        "**➡️ Send Question**, or type a question directly."
    )

    st.write("### ✨ What can I ask?")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.info(
            "**📚 Academic**\n\n"
            "Exams, attendance and academic support."
        )

    with col2:
        st.info(
            "**📝 Administration**\n\n"
            "Admissions, certificates and college office."
        )

    with col3:
        st.info(
            "**📖 Student Services**\n\n"
            "Library and student services."
        )

    st.write("### 💡 Try asking")

    st.write(
        "• What are the college working hours?\n\n"
        "• How can I get a bonafide certificate?\n\n"
        "• Where can I find the examination timetable?\n\n"
        "• How can I borrow a library book?"
    )

    st.divider()


# =========================================================
# FIRST RECORDING / TEXT QUESTION
# =========================================================

if not st.session_state.conversation:
    st.write("### 🎤 Ask your first question")
    _render_question_inputs("first")


# =========================================================
# CONVERSATION HISTORY
# =========================================================

if st.session_state.conversation:
    st.write("### 💬 Conversation")

    for item in st.session_state.conversation:
        with st.chat_message("user", avatar="🧑‍🎓"):
            st.write(item["question"])

        with st.chat_message("assistant", avatar="🤖"):
            st.write(item["answer"])

            confidence_label, confidence_score = get_confidence(
                item.get("results", [])
            )

            st.caption(
                f"{confidence_label} • "
                f"FAQ match: {confidence_score:.3f}"
            )

            if item.get("audio"):
                audio_path = Path(item["audio"])
                if audio_path.exists():
                    audio_format = (
                        "audio/mp3"
                        if audio_path.suffix.lower() == ".mp3"
                        else "audio/wav"
                    )
                    st.audio(str(audio_path), format=audio_format)

            results = item.get("results", [])

            if results:
                with st.expander(f"🔎 View RAG Sources ({len(results)})"):
                    st.caption(
                        "FAQ entries retrieved from the "
                        "college knowledge base."
                    )

                    for source_index, result in enumerate(results, start=1):
                        st.markdown(f"**🔎 Source {source_index}**")

                        score = result.get("score")
                        if score is not None:
                            st.progress(min(max(float(score), 0.0), 1.0))
                            st.caption(f"Relevance score: {float(score):.3f}")

                        st.write(
                            result.get(
                                "text",
                                "FAQ information unavailable.",
                            )
                        )

                        if source_index < len(results):
                            st.divider()


# =========================================================
# NEW QUESTION
# =========================================================

if st.session_state.conversation:
    st.divider()
    st.write("### 🎤 Ask another question")
    _render_question_inputs(st.session_state.question_count)


# =========================================================
# NEW CONVERSATION
# =========================================================

if st.session_state.conversation:
    st.divider()

    if st.button("🔄 Start New Conversation", use_container_width=True):
        st.session_state.conversation = []
        st.session_state.question_count = 0
        st.rerun()


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    f"Campus Voice AI • College FAQ Assistant • "
    f"Whisper + RAG + {llm_provider} + Piper"
)
