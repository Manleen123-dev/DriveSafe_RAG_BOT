"""Unit tests for retrieval evaluation metrics and conversational memory."""

import json
from pathlib import Path

from src.chunker import Chunk
from src.embedder import Embedder
from src.evaluate import compute_metrics
from src.memory import ConversationMemory, rewrite_query
from src.retriever import FaissRetriever


def test_conversation_memory_sliding_window():
    mem = ConversationMemory(max_messages=4)
    for i in range(1, 5):
        mem.add_user_message(f"Question {i}")
        mem.add_assistant_message(f"Answer {i}")

    history = mem.get_history()
    assert len(history) == 4
    assert history[0].content == "Question 3"
    assert history[-1].content == "Answer 4"

    mem.clear()
    assert mem.get_history() == []


def test_query_rewriter_uses_history_and_callback():
    mem = ConversationMemory(max_messages=6)
    # No history -> unchanged
    assert rewrite_query("What is the deductible for 1600cc?", mem) == "What is the deductible for 1600cc?"

    mem.add_user_message("Hi, I have a 1600cc car. What will my compulsory deductible be?")
    mem.add_assistant_message("Your compulsory deductible is ₹2,000 per claim.")

    rewritten = rewrite_query(
        "And what if it were a 2200cc car?",
        mem,
        llm_rewriter=lambda q, h: "What is the compulsory deductible for a 2200cc car?",
    )
    assert "2200cc" in rewritten
    assert "deductible" in rewritten.lower()


def test_compute_metrics_perfect_and_partial():
    chunks = [
        Chunk(
            chunk_id="c1",
            policy_name="Drive-Safe Essential",
            policy_code="DS-ESS-2026",
            section="SECTION 2: DEDUCTIBLES & DISCOUNTS",
            page_number=1,
            raw_text="Compulsory Deductible above 1500cc is ₹2,000 per claim.",
            text="[Policy: Drive-Safe Essential | Page 1 | SECTION 2]\nCompulsory Deductible above 1500cc is ₹2,000 per claim.",
        ),
        Chunk(
            chunk_id="c2",
            policy_name="Drive-Safe Comprehensive",
            policy_code="DS-CMP-2026",
            section="SECTION 4: GENERAL EXCLUSIONS",
            page_number=2,
            raw_text="Personal Belongings: theft of laptops is excluded.",
            text="[Policy: Drive-Safe Comprehensive | Page 2 | SECTION 4]\nPersonal Belongings: theft of laptops is excluded.",
        ),
    ]
    embedder = Embedder()
    retriever = FaissRetriever(embedder)
    retriever.build_index(chunks)

    eval_items = [
        {
            "query": "Does Comprehensive cover my stolen laptop?",
            "relevant": [{"policy_code": "DS-CMP-2026", "section_prefix": "SECTION 4"}],
        }
    ]
    metrics = compute_metrics(retriever, eval_items, k=2)
    assert metrics.mrr == 1.0
    assert metrics.recall_at_k == 1.0
    assert metrics.precision_at_k == 0.5


def test_eval_dataset_valid_json():
    data = json.loads(Path("eval/eval_dataset.json").read_text(encoding="utf-8"))
    assert len(data) >= 6
