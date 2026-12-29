"""Retrieval evaluation script computing MRR, Recall@K, and Precision@K."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Set, Tuple

from src.chunker import Chunk, chunk_fixed_size, chunk_structure_aware
from src.embedder import Embedder
from src.ingest import load_all_policies
from src.retriever import FaissRetriever


@dataclass
class RetrievalMetrics:
    """Aggregated retrieval metrics across an evaluation dataset."""

    num_queries: int
    k: int
    mrr: float
    recall_at_k: float
    precision_at_k: float


def _is_relevant(chunk: Chunk, relevant_specs: List[Dict[str, str]]) -> bool:
    """Check if a chunk matches any ground-truth (policy_code, section_prefix)."""
    for spec in relevant_specs:
        code_match = chunk.policy_code == spec["policy_code"]
        sec_prefix = spec["section_prefix"].upper()
        sec_match = chunk.section.upper().startswith(sec_prefix) or (
            sec_prefix in chunk.raw_text.upper()
        )
        if code_match and sec_match:
            return True
    return False


def compute_metrics(
    retriever: FaissRetriever,
    eval_items: List[Dict],
    k: int = 4,
) -> RetrievalMetrics:
    """Compute MRR, Recall@K, and Precision@K on a labelled evaluation set."""
    if not eval_items:
        raise ValueError("Evaluation dataset is empty.")

    reciprocal_ranks: List[float] = []
    recalls: List[float] = []
    precisions: List[float] = []

    for item in eval_items:
        query = item["query"]
        relevant_specs = item["relevant"]
        results = retriever.retrieve(query, top_k=k)

        first_rel_rank = 0
        matched_specs: Set[Tuple[str, str]] = set()
        relevant_hits = 0

        for rank, res in enumerate(results, start=1):
            if _is_relevant(res.chunk, relevant_specs):
                relevant_hits += 1
                if first_rel_rank == 0:
                    first_rel_rank = rank
                for spec in relevant_specs:
                    if res.chunk.policy_code == spec["policy_code"] and (
                        res.chunk.section.upper().startswith(spec["section_prefix"].upper())
                        or spec["section_prefix"].upper() in res.chunk.raw_text.upper()
                    ):
                        matched_specs.add((spec["policy_code"], spec["section_prefix"]))

        reciprocal_ranks.append(1.0 / first_rel_rank if first_rel_rank > 0 else 0.0)
        total_rel = len(relevant_specs)
        recalls.append(len(matched_specs) / total_rel if total_rel > 0 else 0.0)
        precisions.append(relevant_hits / k if k > 0 else 0.0)

    n = len(eval_items)
    return RetrievalMetrics(
        num_queries=n,
        k=k,
        mrr=sum(reciprocal_ranks) / n,
        recall_at_k=sum(recalls) / n,
        precision_at_k=sum(precisions) / n,
    )


def run_evaluation(
    data_dir: str | Path = "data",
    eval_path: str | Path = "eval/eval_dataset.json",
    k_values: Tuple[int, ...] = (3, 4),
) -> Dict[str, Dict[int, RetrievalMetrics]]:
    """Compare structure-aware vs fixed-size chunking on the policy PDFs."""
    pages = load_all_policies(data_dir)
    with open(eval_path, "r", encoding="utf-8") as f:
        eval_items = json.load(f)

    embedder = Embedder()
    strategies = {
        "structure_aware": chunk_structure_aware(pages),
        "fixed_500_100": chunk_fixed_size(pages, chunk_size=500, overlap=100),
    }

    report: Dict[str, Dict[int, RetrievalMetrics]] = {}
    for name, chunks in strategies.items():
        retriever = FaissRetriever(embedder)
        retriever.build_index(chunks)
        report[name] = {k: compute_metrics(retriever, eval_items, k=k) for k in k_values}

    return report


if __name__ == "__main__":
    results = run_evaluation()
    for strategy, by_k in results.items():
        print(f"\n=== Strategy: {strategy} ===")
        for k, metrics in by_k.items():
            print(
                f"K={k} | MRR={metrics.mrr:.3f} | "
                f"Recall@{k}={metrics.recall_at_k:.3f} | "
                f"Precision@{k}={metrics.precision_at_k:.3f}"
            )
