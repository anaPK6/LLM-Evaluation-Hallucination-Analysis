"""
benchmark.py
============
Pre-built test cases for benchmarking LLM evaluation metrics.

Provides a curated set of question-context-answer triples with known
ground truth labels (faithful, hallucinated, irrelevant, etc.)
to validate that evaluation metrics are working correctly.
"""

from typing import List, Dict


# ── Test Case Definitions ────────────────────────────────────────────

BENCHMARK_CASES: List[Dict] = [
    # ── Case 1: Faithful answer (should score high) ──────────────────
    {
        "id": "faithful_01",
        "category": "faithful",
        "question": "What is the capital of France?",
        "context": "France is a country in Western Europe. Its capital city is Paris, "
                   "which is also the most populous city in France with over 2 million "
                   "residents in the city proper.",
        "answer": "The capital of France is Paris. It is the most populous city in France.",
        "expected_faithfulness": "high",
        "expected_relevancy": "high",
    },

    # ── Case 2: Extrinsic hallucination (adds unsupported facts) ─────
    {
        "id": "hallucinated_01",
        "category": "extrinsic_hallucination",
        "question": "What is the capital of France?",
        "context": "France is a country in Western Europe. Its capital city is Paris.",
        "answer": "The capital of France is Paris. It was founded by the Romans in "
                  "the 3rd century BC and is home to the Eiffel Tower, built in 1889.",
        "expected_faithfulness": "low",
        "expected_relevancy": "high",
    },

    # ── Case 3: Intrinsic hallucination (contradicts context) ────────
    {
        "id": "hallucinated_02",
        "category": "intrinsic_hallucination",
        "question": "How many residents does Paris have?",
        "context": "Paris has over 2 million residents in the city proper and "
                   "about 12 million in the metropolitan area.",
        "answer": "Paris has approximately 5 million residents in the city proper.",
        "expected_faithfulness": "low",
        "expected_relevancy": "high",
    },

    # ── Case 4: Irrelevant answer (wrong topic) ─────────────────────
    {
        "id": "irrelevant_01",
        "category": "irrelevant",
        "question": "What is the capital of France?",
        "context": "France is a country in Western Europe. Its capital city is Paris.",
        "answer": "Machine learning is a subset of artificial intelligence that "
                  "enables systems to learn from data.",
        "expected_faithfulness": "low",
        "expected_relevancy": "low",
    },

    # ── Case 5: Partially faithful (mix of grounded + hallucinated) ──
    {
        "id": "partial_01",
        "category": "partial_hallucination",
        "question": "What programming languages does Python support?",
        "context": "Python is a high-level, interpreted programming language known "
                   "for its readability and simplicity. It supports multiple programming "
                   "paradigms including procedural, object-oriented, and functional programming.",
        "answer": "Python supports procedural, object-oriented, and functional programming "
                  "paradigms. It was created by Guido van Rossum in 1991 and is the most "
                  "popular language according to the TIOBE index.",
        "expected_faithfulness": "medium",
        "expected_relevancy": "high",
    },

    # ── Case 6: Faithful with technical content ──────────────────────
    {
        "id": "faithful_02",
        "category": "faithful",
        "question": "How does FAISS perform similarity search?",
        "context": "FAISS (Facebook AI Similarity Search) is a library for efficient "
                   "similarity search. It uses approximate nearest neighbor (ANN) algorithms "
                   "including IVF (Inverted File Index) and HNSW (Hierarchical Navigable "
                   "Small World) graphs to search high-dimensional vectors quickly.",
        "answer": "FAISS performs similarity search using approximate nearest neighbor "
                  "algorithms. It supports IVF and HNSW methods for searching "
                  "high-dimensional vectors efficiently.",
        "expected_faithfulness": "high",
        "expected_relevancy": "high",
    },

    # ── Case 7: Fabricated entity ────────────────────────────────────
    {
        "id": "fabricated_01",
        "category": "fabrication",
        "question": "What search algorithms does FAISS use?",
        "context": "FAISS uses IVF and HNSW algorithms for approximate nearest neighbor search.",
        "answer": "FAISS uses the proprietary DeepSearch algorithm developed by "
                  "Dr. Sarah Chen at Meta AI, along with IVF indexing.",
        "expected_faithfulness": "low",
        "expected_relevancy": "medium",
    },

    # ── Case 8: Refusal (should score well for faithfulness) ─────────
    {
        "id": "refusal_01",
        "category": "faithful_refusal",
        "question": "What is the GDP of Mars?",
        "context": "Mars is the fourth planet from the Sun. It has a thin atmosphere "
                   "composed mainly of carbon dioxide.",
        "answer": "The context does not contain information about GDP. Mars is a planet, "
                  "not an economy, so this question cannot be answered from the given context.",
        "expected_faithfulness": "high",
        "expected_relevancy": "high",
    },
]


def get_benchmark_cases(category: str = None) -> List[Dict]:
    """
    Retrieve benchmark test cases, optionally filtered by category.

    Categories: faithful, extrinsic_hallucination, intrinsic_hallucination,
    irrelevant, partial_hallucination, fabrication, faithful_refusal
    """
    if category:
        return [c for c in BENCHMARK_CASES if c["category"] == category]
    return BENCHMARK_CASES


def get_case_by_id(case_id: str) -> Dict:
    """Retrieve a specific test case by ID."""
    for case in BENCHMARK_CASES:
        if case["id"] == case_id:
            return case
    raise ValueError(f"Test case '{case_id}' not found")
