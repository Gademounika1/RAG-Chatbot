import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from groq import GroqError

from rag_chatbot import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_GROQ_MODEL,
    RAGChatbot,
    create_vector_index,
    generate_with_groq,
    load_records,
)


ROOT_DIR = Path(__file__).resolve().parent
DATASET_PATH = ROOT_DIR / "data" / "university_faq.csv"

load_dotenv(ROOT_DIR / ".env")

st.set_page_config(page_title="University FAQ Chatbot", page_icon="🎓")
st.title("University FAQ Chatbot")
st.caption("Ask questions about the university. Answers are grounded in the included FAQ dataset.")


@st.cache_resource(show_spinner="Loading the FAQ dataset and building the search index...")
def load_search_resources(dataset_path: str, embedding_model: str):
    records = load_records(dataset_path)
    embedder, index = create_vector_index(records, embedding_model)
    return records, embedder, index


with st.sidebar:
    st.header("Configuration")
    groq_api_key = st.text_input(
        "Groq API key",
        value=os.getenv("GROQ_API_KEY", ""),
        type="password",
        help="Set GROQ_API_KEY in your environment or enter it here.",
    )
    groq_model = st.text_input(
        "Groq model",
        value=os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL),
    )
    st.caption(f"Embedding model: `{DEFAULT_EMBEDDING_MODEL}`")
    st.caption(f"Dataset: `{DATASET_PATH.name}`")

if not groq_api_key:
    st.info("Add a Groq API key in the sidebar to start chatting.")

try:
    records, embedder, index = load_search_resources(
        str(DATASET_PATH), DEFAULT_EMBEDDING_MODEL
    )
except (FileNotFoundError, OSError, ValueError, ImportError, RuntimeError) as exc:
    st.error(f"Could not load the FAQ search index: {exc}")
    st.stop()

st.caption(f"Loaded {len(records)} unique FAQ records.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Retrieved FAQ sources"):
                for source in message["sources"]:
                    st.markdown(
                        f"- **{source['source']}** "
                        f"(similarity: {source['score']:.3f}) — {source['text']}"
                    )

question = st.chat_input(
    "Ask a question about the university",
    disabled=not bool(groq_api_key),
)
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    def answer_generator(context: str, user_question: str) -> str:
        return generate_with_groq(
            context=context,
            question=user_question,
            api_key=groq_api_key,
            model=groq_model,
        )

    chatbot = RAGChatbot(records, embedder, index, answer_generator)
    with st.chat_message("assistant"):
        with st.spinner("Searching the FAQ and preparing an answer..."):
            try:
                answer, sources = chatbot.answer(question)
            except (GroqError, ImportError, ValueError, RuntimeError) as exc:
                st.error(f"Could not generate an answer: {exc}")
                st.stop()

        st.markdown(answer)
        if sources:
            with st.expander("Retrieved FAQ sources"):
                for source in sources:
                    st.markdown(
                        f"- **{source['source']}** "
                        f"(similarity: {source['score']:.3f}) — {source['text']}"
                    )
    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
