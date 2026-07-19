"""
hallucination_detector.py
=========================
Detects and categorizes hallucinations in LLM-generated responses.

Hallucination Types
-------------------
1. Intrinsic   : Contradicts the source material
2. Extrinsic   : Adds information not present in any source
3. Fabrication : Invents entities, dates, or facts
4. Unfaithful  : Misrepresents the source content

Detection Strategies
--------------------
- Claim extraction → verification pipeline
- Entity cross-referencing with context
- Confidence calibration analysis
- Self-consistency checking (sample multiple outputs)
"""

import re
import numpy as np
from typing import Dict, List, Tuple
from dataclasses import dataclass, field
from langchain_ollama import ChatOllama


@dataclass
class HallucinationReport:
    """Detailed hallucination analysis for a single response."""
    total_claims: int
    supported_claims: int
    unsupported_claims: int
    hallucination_rate: float
    hallucination_type: str          # intrinsic, extrinsic, or mixed
    claims: List[Dict] = field(default_factory=list)
    self_consistency_score: float = 0.0


def extract_claims(
    judge: ChatOllama,
    answer: str,
) -> List[str]:
    """
    Use the LLM to decompose an answer into atomic factual claims.

    Atomic claims are individual, verifiable statements.
    Example: "Einstein, born in 1879, developed relativity"
    → ["Einstein was born in 1879", "Einstein developed relativity"]
    """
    prompt = f"""Extract all factual claims from the following text.
Each claim should be a single, atomic, verifiable statement.
List one claim per line, prefixed with "- ".

Text: {answer}

Claims:"""

    response = judge.invoke(prompt).content
    claims = [
        line.strip().lstrip("- ").strip()
        for line in response.strip().split("\n")
        if line.strip().startswith("- ") or line.strip().startswith("•")
    ]
    # Fallback: if no bullet points found, split by sentences
    if not claims:
        claims = [s.strip() for s in re.split(r'[.!?]+', answer) if len(s.strip()) > 10]
    return claims


def verify_claim(
    judge: ChatOllama,
    claim: str,
    context: str,
) -> Dict:
    """
    Verify a single claim against the provided context.

    Returns verdict: supported, contradicted, or not_found.
    """
    prompt = f"""Determine if the following claim is supported by the context.

Claim: {claim}
Context: {context}

Respond with exactly one of:
VERDICT: supported (the context explicitly supports this claim)
VERDICT: contradicted (the context explicitly contradicts this claim)
VERDICT: not_found (the context neither supports nor contradicts this claim)

Then briefly explain why in one sentence starting with REASON:"""

    response = judge.invoke(prompt).content

    # Parse verdict
    verdict = "not_found"  # default
    for v in ["supported", "contradicted", "not_found"]:
        if v in response.lower():
            verdict = v
            break

    # Parse reason
    reason = ""
    reason_match = re.search(r"REASON:\s*(.+)", response, re.IGNORECASE)
    if reason_match:
        reason = reason_match.group(1).strip()

    return {
        "claim": claim,
        "verdict": verdict,
        "reason": reason,
    }


def detect_hallucinations(
    judge: ChatOllama,
    question: str,
    answer: str,
    context: str,
) -> HallucinationReport:
    """
    Full hallucination detection pipeline.

    Steps:
      1. Extract atomic claims from the answer
      2. Verify each claim against the context
      3. Classify hallucination type
      4. Compute hallucination rate
    """
    # Step 1: Extract claims
    claims = extract_claims(judge, answer)

    if not claims:
        return HallucinationReport(
            total_claims=0, supported_claims=0, unsupported_claims=0,
            hallucination_rate=0.0, hallucination_type="none", claims=[]
        )

    # Step 2: Verify each claim
    verified_claims = []
    for claim in claims:
        result = verify_claim(judge, claim, context)
        verified_claims.append(result)

    # Step 3: Compute metrics
    supported = sum(1 for c in verified_claims if c["verdict"] == "supported")
    contradicted = sum(1 for c in verified_claims if c["verdict"] == "contradicted")
    not_found = sum(1 for c in verified_claims if c["verdict"] == "not_found")
    total = len(verified_claims)

    unsupported = contradicted + not_found
    hallucination_rate = unsupported / total if total > 0 else 0.0

    # Step 4: Classify type
    if contradicted > 0 and not_found > 0:
        h_type = "mixed"
    elif contradicted > 0:
        h_type = "intrinsic"  # contradicts source
    elif not_found > 0:
        h_type = "extrinsic"  # adds unsupported info
    else:
        h_type = "none"

    return HallucinationReport(
        total_claims=total,
        supported_claims=supported,
        unsupported_claims=unsupported,
        hallucination_rate=round(hallucination_rate, 4),
        hallucination_type=h_type,
        claims=verified_claims,
    )


def self_consistency_check(
    judge: ChatOllama,
    question: str,
    context: str,
    n_samples: int = 3,
) -> Tuple[float, List[str]]:
    """
    Self-consistency check: ask the same question multiple times
    and measure agreement between responses.

    Intuition: if the model is confident and grounded, it should
    give consistent answers. High variance → low confidence →
    higher hallucination risk.

    Returns
    -------
    Tuple of (consistency_score, list of responses)
    """
    prompt = f"""Answer the following question using ONLY the context provided.
Be concise and factual.

Context: {context}
Question: {question}

Answer:"""

    responses = []
    for _ in range(n_samples):
        # Use slightly different temperature for diversity
        temp_judge = ChatOllama(
            model=judge.model,
            base_url=judge.base_url,
            temperature=0.7,
        )
        response = temp_judge.invoke(prompt).content.strip()
        responses.append(response)

    # Measure pairwise token overlap
    overlaps = []
    for i in range(len(responses)):
        for j in range(i + 1, len(responses)):
            tokens_i = set(re.findall(r'\w+', responses[i].lower()))
            tokens_j = set(re.findall(r'\w+', responses[j].lower()))
            if tokens_i | tokens_j:
                overlap = len(tokens_i & tokens_j) / len(tokens_i | tokens_j)
                overlaps.append(overlap)

    consistency = float(np.mean(overlaps)) if overlaps else 0.0
    return round(consistency, 4), responses


def entity_hallucination_check(
    answer: str,
    context: str,
) -> Dict:
    """
    Fast NLP-based check: find named entities in the answer that
    don't appear in the context (potential fabrications).

    Uses simple capitalized-word heuristic (no NER model needed).
    """
    def extract_entities(text: str) -> set:
        # Simple heuristic: capitalized multi-word phrases
        words = text.split()
        entities = set()
        for i, word in enumerate(words):
            if word[0].isupper() and len(word) > 1 and word.isalpha():
                entities.add(word.lower())
        return entities

    answer_entities = extract_entities(answer)
    context_entities = extract_entities(context)

    # Common words that are often capitalized but aren't entities
    stopwords = {"the", "a", "an", "in", "on", "at", "is", "it", "this", "that", "i"}
    answer_entities -= stopwords
    context_entities -= stopwords

    novel_entities = answer_entities - context_entities

    return {
        "answer_entities": answer_entities,
        "context_entities": context_entities,
        "novel_entities": novel_entities,  # potentially hallucinated
        "novel_entity_rate": len(novel_entities) / len(answer_entities) if answer_entities else 0.0,
    }
