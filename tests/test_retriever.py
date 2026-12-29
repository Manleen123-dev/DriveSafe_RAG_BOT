"""Unit tests for Embedder and FaissRetriever."""

import numpy as np

from src.chunker import Chunk
from src.embedder import Embedder
from src.retriever import FaissRetriever


def _sample_chunks():
    return [
        Chunk(
            chunk_id="ess_s2",
            policy_name="Drive-Safe Essential",
            policy_code="DS-ESS-2026",
            section="SECTION 2: DEDUCTIBLES & DISCOUNTS",
            page_number=1,
            raw_text="Compulsory Deductible for cars above 1500cc is ₹2,000 per claim. Voluntary deductible gives 10% discount.",
            text="[Policy: Drive-Safe Essential | Page 1 | SECTION 2: DEDUCTIBLES & DISCOUNTS]\nCompulsory Deductible for cars above 1500cc is ₹2,000 per claim. Voluntary deductible gives 10% discount.",
        ),
        Chunk(
            chunk_id="cmp_s3",
            policy_name="Drive-Safe Comprehensive",
            policy_code="DS-CMP-2026",
            section="SECTION 3: OPTIONAL ADD-ONS",
            page_number=2,
            raw_text="Zero Depreciation Cover eliminates depreciation deductions, valid for up to 2 claims per policy year.",
            text="[Policy: Drive-Safe Comprehensive | Page 2 | SECTION 3: OPTIONAL ADD-ONS]\nZero Depreciation Cover eliminates depreciation deductions, valid for up to 2 claims per policy year.",
        ),
        Chunk(
            chunk_id="cmp_s4",
            policy_name="Drive-Safe Comprehensive",
            policy_code="DS-CMP-2026",
            section="SECTION 4: GENERAL EXCLUSIONS",
            page_number=2,
            raw_text="Personal Belongings: Loss or theft of personal electronics, laptops, luggage, or valuables kept inside the vehicle.",
            text="[Policy: Drive-Safe Comprehensive | Page 2 | SECTION 4: GENERAL EXCLUSIONS]\nPersonal Belongings: Loss or theft of personal electronics, laptops, luggage, or valuables kept inside the vehicle.",
        ),
    ]


def test_embedder_normalization():
    embedder = Embedder()
    vecs = embedder.encode_texts(["compulsory deductible for 2200cc car"])
    assert vecs.shape == (1, 384)
    norm = float(np.linalg.norm(vecs[0]))
    assert abs(norm - 1.0) < 1e-5


def test_faiss_retriever_ranks_relevant_chunk_first():
    embedder = Embedder()
    retriever = FaissRetriever(embedder)
    retriever.build_index(_sample_chunks())

    results = retriever.retrieve("Is my stolen laptop covered?", top_k=2)
    assert len(results) == 2
    assert results[0].chunk.chunk_id == "cmp_s4"
    assert results[0].score > results[1].score
