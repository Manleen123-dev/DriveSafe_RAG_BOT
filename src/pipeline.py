"""End-to-end RAG pipeline combining ingestion, chunking, FAISS retrieval, memory, and generation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from src.chunker import Chunk, chunk_structure_aware
from src.embedder import Embedder
from src.generator import GroqPolicyGenerator, PolicyResponse
from src.ingest import PageDocument, load_all_policies
from src.memory import ConversationMemory, rewrite_query
from src.retriever import FaissRetriever, RetrievedChunk


@dataclass
class TurnResult:
    """Full output of a single chatbot turn, useful for UI display and test logs."""

    user_query: str
    rewritten_query: str
    retrieved_chunks: List[RetrievedChunk]
    response: PolicyResponse


class DriveSafeRAGPipeline:
    """Orchestrates retrieval, conversational memory, and grounded generation."""

    def __init__(
        self,
        data_dir: str | Path = "data",
        top_k: int = 4,
        max_history_messages: int = 6,
        api_key: Optional[str] = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.top_k = top_k
        self.pages: List[PageDocument] = load_all_policies(self.data_dir)
        self.chunks: List[Chunk] = chunk_structure_aware(self.pages)

        self.embedder = Embedder()
        self.retriever = FaissRetriever(self.embedder)
        self.retriever.build_index(self.chunks)

        self.memory = ConversationMemory(max_messages=max_history_messages)
        self.generator = GroqPolicyGenerator(api_key=api_key)

    def ask(self, user_query: str, top_k: Optional[int] = None) -> TurnResult:
        """Process one customer question with memory, query rewriting, retrieval, and grounding."""
        history_text = self.memory.format_history()
        standalone_query = rewrite_query(
            user_query,
            self.memory,
            llm_rewriter=self.generator.rewrite_query,
        )

        k = top_k or self.top_k
        if user_query.count("?") >= 2 or re.search(r"(?:^|\s)[1-9][.)]\s", user_query):
            k = max(k, 8)
        retrieved = self.retriever.retrieve(standalone_query, top_k=k)
        response = self.generator.generate_answer(
            user_query=user_query,
            retrieved_chunks=retrieved,
            history_text=history_text,
        )

        self.memory.add_user_message(user_query)
        self.memory.add_assistant_message(response.reply)

        return TurnResult(
            user_query=user_query,
            rewritten_query=standalone_query,
            retrieved_chunks=retrieved,
            response=response,
        )

    def reset_conversation(self) -> None:
        """Clear conversational memory for a fresh session."""
        self.memory.clear()
