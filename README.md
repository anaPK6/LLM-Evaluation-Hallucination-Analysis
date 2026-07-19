# LLM Evaluation & Hallucination Risk Analysis

Comprehensive evaluation framework for measuring LLM response quality, faithfulness, and hallucination risk using **LLM-as-a-Judge** and **NLP-based** metrics.

## Architecture

```
Question + Context + LLM Answer
        │
        ├──► Faithfulness Eval (LLM Judge)
        │       └── Claim extraction → verification → score
        │
        ├──► Answer Relevancy (LLM Judge)
        │
        ├──► Context Precision (LLM Judge)
        │       └── Per-chunk relevance assessment
        │
        ├──► Hallucination Detection
        │       ├── Claim-level verification
        │       ├── Type classification (intrinsic/extrinsic/fabrication)
        │       ├── Self-consistency check (multi-sample agreement)
        │       └── Entity hallucination check (NLP-based)
        │
        ├──► Response Grounding (N-gram overlap)
        │
        └──► Semantic Similarity (Jaccard + F1)
```

## Hallucination Types Detected

| Type       | Description                               | Example                        |
|------------|-------------------------------------------|--------------------------------|
| Intrinsic  | Contradicts the source context            | "Paris has 5M residents" (actual: 2M) |
| Extrinsic  | Adds information not in context           | "Founded by Romans in 3rd century BC" |
| Fabrication| Invents entities, names, or dates         | "Dr. Sarah Chen's DeepSearch algorithm" |
| Mixed      | Combination of the above                  | —                              |

## Tech Stack

Ollama (LLM-as-a-Judge) · LangChain · NLP heuristics · Custom benchmark suite

## Setup

```bash
ollama pull llama3
pip install -r requirements.txt
```

## Project Structure

```
├── src/
│   ├── evaluator.py               # 5 evaluation metrics
│   ├── hallucination_detector.py   # Hallucination detection pipeline
│   └── benchmark.py               # 8 curated test cases
├── notebook.ipynb                  # Full evaluation demo
├── requirements.txt
└── README.md
```
