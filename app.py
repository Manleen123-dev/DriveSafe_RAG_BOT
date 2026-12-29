"""Streamlit frontend for the Drive-Safe Motor Insurance RAG Chatbot."""

from __future__ import annotations

import os
import re
from pathlib import Path

import groq
import streamlit as st
from dotenv import load_dotenv

from src.chunker import chunk_structure_aware
from src.embedder import Embedder
from src.generator import GroqPolicyGenerator, ServiceRateLimitError
from src.ingest import load_all_policies
from src.memory import ConversationMemory, rewrite_query
from src.retriever import FaissRetriever

load_dotenv()

st.set_page_config(
    page_title="Drive-Safe Insurance Assistant",
    page_icon="🚗",
    layout="centered",
)


@st.cache_resource(show_spinner="Loading Drive-Safe policy documents & FAISS index...")
def load_retrieval_components(data_dir: str = "data"):
    pages = load_all_policies(data_dir)
    chunks = chunk_structure_aware(pages)
    embedder = Embedder()
    retriever = FaissRetriever(embedder)
    retriever.build_index(chunks)
    policy_names = sorted({c.policy_name for c in chunks})
    return retriever, policy_names, len(chunks)


def init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "memory" not in st.session_state:
        st.session_state.memory = ConversationMemory(max_messages=6)


def _get_groq_api_key() -> str:
    """Resolve GROQ_API_KEY from environment variables or Streamlit secrets."""
    env_key = os.getenv("GROQ_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        return str(st.secrets.get("GROQ_API_KEY", "")).strip()
    except Exception:
        return ""


def main() -> None:
    init_session_state()

    st.title("Drive-Safe Motor Insurance Assistant")
    st.caption(
        "Ask questions about **Drive-Safe Essential** and **Drive-Safe Comprehensive** policies. "
        "Answers are strictly grounded in the policy documents."
    )

    data_path = Path("data")
    if not data_path.exists() or not list(data_path.glob("*.pdf")):
        st.error(
            "No policy PDFs found in `data/`. Please place the Drive-Safe Essential and "
            "Drive-Safe Comprehensive PDFs inside `data/` and refresh."
        )
        return

    api_key = _get_groq_api_key()
    if not api_key:
        st.error(
            "Missing `GROQ_API_KEY`. Set it as an environment variable, in `.env`, "
            "or in Streamlit secrets."
        )
        return

    retriever, policy_names, chunk_count = load_retrieval_components("data")
    generator = GroqPolicyGenerator(api_key=api_key)

    with st.sidebar:
        st.header("Policy Knowledge Base")
        for name in policy_names:
            st.markdown(f"- **{name}**")
        st.caption(f"Indexed chunks: `{chunk_count}` (FAISS IndexFlatIP)")

        top_k = st.slider("Retrieved chunks (Top-K)", min_value=2, max_value=6, value=4)

        if st.button("New Conversation", use_container_width=True):
            st.session_state.messages = []
            st.session_state.memory.clear()
            st.rerun()

    # Render existing chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                if not msg.get("is_supported", True):
                    st.warning("Information not available in the supplied policy documents.")
                elif msg.get("source_quote"):
                    with st.expander("View Policy Reference"):
                        st.markdown(f"> {msg['source_quote']}")
                        if msg.get("sources"):
                            st.caption("Retrieved from: " + ", ".join(msg["sources"]))

    # Handle new user input
    if user_prompt := st.chat_input("Ask about deductibles, coverage, add-ons, or claims..."):
        st.session_state.messages.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching policy documents..."):
                    history_text = st.session_state.memory.format_history()
                    standalone_query = rewrite_query(
                        user_prompt,
                        st.session_state.memory,
                        llm_rewriter=generator.rewrite_query,
                    )
                    effective_k = (
                        max(top_k, 8)
                        if user_prompt.count("?") >= 2
                        or re.search(r"(?:^|\s)[1-9][.)]\s", user_prompt)
                        else top_k
                    )
                    retrieved = retriever.retrieve(standalone_query, top_k=effective_k)
                    result = generator.generate_answer(
                        user_query=user_prompt,
                        retrieved_chunks=retrieved,
                        history_text=history_text,
                    )
            except ServiceRateLimitError:
                st.warning(
                    "The AI service has temporarily reached its request limit. "
                    "Please wait a moment and try your question again."
                )
                st.session_state.messages.pop()
                return
            except groq.APIError:
                st.error(
                    "The AI service is temporarily unavailable. Please try again shortly."
                )
                st.session_state.messages.pop()
                return

            st.markdown(result.reply)
            sources = sorted(
                {f"{r.chunk.policy_name} (p.{r.chunk.page_number})" for r in retrieved}
            )
            if not result.is_supported:
                st.warning("Information not available in the supplied policy documents.")
            elif result.source_quote:
                with st.expander("View Policy Reference"):
                    st.markdown(f"> {result.source_quote}")
                    if sources:
                        st.caption("Retrieved from: " + ", ".join(sources))

        st.session_state.memory.add_user_message(user_prompt)
        st.session_state.memory.add_assistant_message(result.reply)
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result.reply,
                "source_quote": result.source_quote,
                "is_supported": result.is_supported,
                "sources": sources,
            }
        )


if __name__ == "__main__":
    main()
