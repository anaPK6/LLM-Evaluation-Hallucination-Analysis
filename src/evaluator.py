"""
evaluator.py
============
Implements LLM evaluation metrics for measuring response quality.

Metrics Implemented
-------------------
1. Faithfulness       : Does the answer stick to provided context?
2. Answer Relevancy   : Does the answer address the question?
3. Context Precision  : Are retrieved contexts actually relevant?
4. Response Grounding : What fraction of claims are supported by evidence?
5. Semantic Similarity: How close is the answer to the expected answer?

Uses Ollama (LLM-as-a-Judge) for faithfulness and relevancy scoring,
and NLP-based methods for grounding and similarity.
"""

import re
import numpy as np
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from langchain_ollama import ChatOllama


@dataclass
class EvalResult:
    """Standardized evaluation result."""
    metric: str
    score: float           # 0.0 to 1.0
    reasoning: str = ""
    details: Dict = field(default_factory=dict)


# ── LLM Judge Initialization ────────────────────────────────────────

def create_judge(
    model_name: str = "llama3.1:8b",
    base_url: str = "http://localhost:11434",
) -> ChatOllama:
    """Create an LLM judge for evaluation. Low temperature for consistency."""
    return ChatOllama(model=model_name, base_url=base_url, temperature=0.0)


# ── 1. Faithfulness ─────────────────────────────────────────────────

def evaluate_faithfulness(
    judge: ChatOllama,
    question: str,
    answer: str,
    context: str,
) -> EvalResult:
    """
    Measures whether the answer contains ONLY information from the context.

    Process:
      1. Extract claims from the answer
      2. Verify each claim against the context
      3. Score = (supported claims) / (total claims)

    A score of 1.0 means every claim in the answer is grounded in context.
    A score below 0.5 indicates significant hallucination risk.
    """
    prompt = f"""You are an evaluation judge. Given a question, an answer, and context,
determine the faithfulness of the answer.

Step 1: List every factual claim made in the answer (one per line, prefix with "CLAIM:").
Step 2: For each claim, determine if it is supported by the context (prefix with "SUPPORTED: yes/no").
Step 3: Calculate faithfulness score = number of supported claims / total claims.

Question: {question}
Context: {context}
Answer: {answer}

Evaluate now. End with exactly: FAITHFULNESS_SCORE: <number between 0.0 and 1.0>"""

    response = judge.invoke(prompt).content

    # Extract score from response
    score = _extract_score(response, "FAITHFULNESS_SCORE")

    return EvalResult(
        metric="faithfulness",
        score=score,
        reasoning=response,
        details={"question": question},
    )


# ── 2. Answer Relevancy ─────────────────────────────────────────────

def evaluate_relevancy(
    judge: ChatOllama,
    question: str,
    answer: str,
) -> EvalResult:
    """
    Measures whether the answer directly addresses the question asked.

    An answer can be faithful (grounded in context) but irrelevant
    (discusses the wrong topic). This metric catches that gap.
    """
    prompt = f"""You are an evaluation judge. Rate how relevant the answer is to the question.

Consider:
- Does the answer address the specific question asked?
- Is the information provided useful for answering the question?
- Does the answer stay on topic?

Question: {question}
Answer: {answer}

Rate relevancy from 0.0 (completely irrelevant) to 1.0 (perfectly relevant).
End with exactly: RELEVANCY_SCORE: <number between 0.0 and 1.0>"""

    response = judge.invoke(prompt).content
    score = _extract_score(response, "RELEVANCY_SCORE")

    return EvalResult(
        metric="answer_relevancy",
        score=score,
        reasoning=response,
    )


# ── 3. Context Precision ────────────────────────────────────────────

def evaluate_context_precision(
    judge: ChatOllama,
    question: str,
    contexts: List[str],
) -> EvalResult:
    """
    Measures how many of the retrieved contexts are actually relevant.

    High precision = retriever is returning focused, useful chunks.
    Low precision = retriever is returning noisy, irrelevant chunks.
    """
    relevance_scores = []
    details = []

    for i, ctx in enumerate(contexts):
        prompt = f"""Is the following context relevant to answering the question?
Question: {question}
Context: {ctx}

Answer with exactly: RELEVANT: yes or RELEVANT: no"""

        response = judge.invoke(prompt).content
        is_relevant = "yes" in response.lower().split("relevant:")[-1]
        relevance_scores.append(1.0 if is_relevant else 0.0)
        details.append({"context_idx": i, "relevant": is_relevant})

    precision = np.mean(relevance_scores) if relevance_scores else 0.0

    return EvalResult(
        metric="context_precision",
        score=float(precision),
        reasoning=f"{sum(relevance_scores)}/{len(contexts)} contexts relevant",
        details={"per_context": details},
    )


# ── 4. Response Grounding (NLP-based) ────────────────────────────────

def evaluate_grounding(
    answer: str,
    context: str,
    ngram_size: int = 3,
) -> EvalResult:
    """
    NLP-based grounding check using n-gram overlap.

    Measures what fraction of n-grams in the answer appear in the context.
    This is a fast, deterministic alternative to LLM-based faithfulness.

    High overlap (>0.6) suggests the answer is well-grounded.
    Low overlap (<0.3) suggests the model may be hallucinating.
    """
    def get_ngrams(text: str, n: int) -> set:
        words = re.findall(r'\w+', text.lower())
        return set(tuple(words[i:i+n]) for i in range(len(words) - n + 1))

    answer_ngrams = get_ngrams(answer, ngram_size)
    context_ngrams = get_ngrams(context, ngram_size)

    if not answer_ngrams:
        return EvalResult(metric="grounding", score=0.0, reasoning="Empty answer")

    overlap = answer_ngrams & context_ngrams
    score = len(overlap) / len(answer_ngrams)

    return EvalResult(
        metric="grounding",
        score=round(score, 4),
        reasoning=f"{len(overlap)}/{len(answer_ngrams)} {ngram_size}-grams found in context",
        details={
            "answer_ngrams": len(answer_ngrams),
            "context_ngrams": len(context_ngrams),
            "overlap": len(overlap),
        },
    )


# ── 5. Semantic Similarity ──────────────────────────────────────────

def evaluate_semantic_similarity(
    answer: str,
    expected_answer: str,
) -> EvalResult:
    """
    Word-overlap based semantic similarity (Jaccard + weighted).

    For production use, replace with embedding-based cosine similarity.
    This implementation avoids external dependencies while still
    capturing meaningful similarity.
    """
    def tokenize(text: str) -> set:
        return set(re.findall(r'\w+', text.lower()))

    answer_tokens = tokenize(answer)
    expected_tokens = tokenize(expected_answer)

    if not answer_tokens or not expected_tokens:
        return EvalResult(metric="semantic_similarity", score=0.0, reasoning="Empty input")

    # Jaccard similarity
    intersection = answer_tokens & expected_tokens
    union = answer_tokens | expected_tokens
    jaccard = len(intersection) / len(union)

    # F1-style overlap
    precision = len(intersection) / len(answer_tokens) if answer_tokens else 0
    recall = len(intersection) / len(expected_tokens) if expected_tokens else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    # Combined score
    score = 0.5 * jaccard + 0.5 * f1

    return EvalResult(
        metric="semantic_similarity",
        score=round(score, 4),
        reasoning=f"Jaccard={jaccard:.3f}, F1={f1:.3f}",
        details={"jaccard": jaccard, "f1": f1, "precision": precision, "recall": recall},
    )


# ── Helper ───────────────────────────────────────────────────────────

def _extract_score(response: str, label: str) -> float:
    """Extract a numeric score from LLM judge response."""
    pattern = rf"{label}:\s*([\d.]+)"
    match = re.search(pattern, response, re.IGNORECASE)
    if match:
        score = float(match.group(1))
        return min(max(score, 0.0), 1.0)  # clamp to [0, 1]
    return 0.5  # default if parsing fails
