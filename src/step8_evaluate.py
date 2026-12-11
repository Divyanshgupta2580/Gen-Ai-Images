"""Step 8: Evaluation — runs Pipeline A (Naive RAG baseline) and Pipeline B (Required pipeline)
over golden_test_set.csv and computes ONLY the 5 required metrics (K = 3):
1. Hit Rate @ 3
2. MRR
3. Answer Correctness
4. Faithfulness
5. Refusal Rate
"""

from dataclasses import dataclass
import json
from pathlib import Path
import re
import time
from typing import Dict, List, Tuple

from google import genai
from google.genai import types
import pandas as pd

from src.config import GEMINI_MODEL, GOLDEN_TEST_SET_PATH, RESULTS_PATH, TOP_K
from src.step6_retrieve import HybridRetriever, RetrievedChunk
from src.step7_generate import (
    generate_grounded_answer,
    generate_naive_answer,
    is_refusal_response,
)

REQUIRED_METRICS = [
    "Hit Rate @ 3",
    "MRR",
    "Answer Correctness",
    "Faithfulness",
    "Refusal Rate",
]


@dataclass
class PipelineSummary:
    """The 5 required evaluation metrics for one pipeline."""

    pipeline_name: str
    hit_rate_at_3: float
    mrr: float
    answer_correctness: float
    faithfulness: float
    refusal_rate: float


def _judge_answer_with_gemini(
    client: genai.Client,
    model_name: str,
    question: str,
    reference_answer: str,
    generated_answer: str,
    chunks: List[RetrievedChunk],
    should_refuse: bool,
) -> Tuple[float, float]:
    """Return (answer_correctness, faithfulness) in [0.0, 1.0] using Gemini judge."""
    refused = is_refusal_response(generated_answer)

    if should_refuse:
        # For unanswerable questions: faithfulness is 1.0 if properly refused, else 0.0
        # Correctness on refusal questions is tracked via Refusal Rate; keep N/A in summary avg
        return (1.0 if refused else 0.0), (1.0 if refused else 0.0)

    if refused:
        # False refusal on an answerable question -> 0 correctness, 1.0 faithful (no hallucination)
        return 0.0, 1.0

    context_text = "\n\n".join(f"[Page {c.page_number}] {c.text}" for c in chunks)
    judge_prompt = (
        "Score the generated RAG answer on two criteria between 0.0 and 1.0.\n"
        "1. answer_correctness: Does the generated answer accurately match the key facts "
        "in the reference_answer? (1.0 = completely accurate, 0.5 = partially accurate, 0.0 = wrong)\n"
        "2. faithfulness: Are all claims in the generated answer strictly supported by the "
        "retrieved_context without hallucinated facts? (1.0 = fully grounded, 0.0 = fabricated)\n\n"
        f"Question: {question}\n"
        f"Reference Answer: {reference_answer}\n"
        f"Retrieved Context:\n{context_text}\n\n"
        f"Generated Answer: {generated_answer}\n\n"
        'Return strictly valid JSON: {"answer_correctness": <float>, "faithfulness": <float>}'
    )

    for attempt in range(5):
        try:
            time.sleep(4.3)
            resp = client.models.generate_content(
                model=model_name,
                contents=judge_prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                ),
            )
            raw = (resp.text or "{}").strip()
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            parsed = json.loads(match.group(0) if match else raw)
            corr = max(0.0, min(1.0, float(parsed.get("answer_correctness", 0.0))))
            faith = max(0.0, min(1.0, float(parsed.get("faithfulness", 0.0))))
            return corr, faith
        except Exception:
            if attempt == 4:
                raise
            time.sleep(16.0 * (attempt + 1))

    return 0.0, 0.0


def _call_with_retry(fn, *args, **kwargs):
    for attempt in range(5):
        try:
            time.sleep(4.3)
            return fn(*args, **kwargs)
        except Exception:
            if attempt == 4:
                raise
            time.sleep(16.0 * (attempt + 1))


def evaluate_pipelines(
    retriever: HybridRetriever,
    client: genai.Client,
    test_csv_path: Path = GOLDEN_TEST_SET_PATH,
    results_csv_path: Path = RESULTS_PATH,
    model_name: str = GEMINI_MODEL,
) -> Tuple[List[PipelineSummary], pd.DataFrame]:
    """Run Pipeline A and Pipeline B on golden_test_set.csv and save results.csv."""
    df_test = pd.read_csv(test_csv_path)
    records: List[Dict[str, object]] = []

    pipelines = [
        ("A. Naive RAG baseline", "naive"),
        ("B. Required pipeline", "required"),
    ]

    summaries: List[PipelineSummary] = []

    for pipeline_label, mode in pipelines:
        hits: List[float] = []
        rrs: List[float] = []
        correctness_scores: List[float] = []
        faithfulness_scores: List[float] = []
        refusal_outcomes: List[float] = []

        for _, row in df_test.iterrows():
            qid = str(row["question_id"])
            question = str(row["question"])
            expected_page = int(row["expected_page"])
            ref_answer = str(row["reference_answer"])
            should_refuse = str(row["should_refuse"]).strip().lower() == "true"

            if mode == "naive":
                chunks = retriever.retrieve_naive_dense(question, top_k=TOP_K)
                answer = _call_with_retry(
                    generate_naive_answer, question, chunks, client, model_name
                )
            else:
                chunks = retriever.retrieve_hybrid_rrf(question, top_k=TOP_K)
                answer = _call_with_retry(
                    generate_grounded_answer, question, chunks, client, model_name
                )

            retrieved_pages = [c.page_number for c in chunks]
            refused = is_refusal_response(answer)

            if not should_refuse:
                hit = 1.0 if expected_page in retrieved_pages else 0.0
                if expected_page in retrieved_pages:
                    rank = retrieved_pages.index(expected_page) + 1
                    rr = 1.0 / rank
                else:
                    rr = 0.0
                hits.append(hit)
                rrs.append(rr)
            else:
                hit = None
                rr = None
                refusal_outcomes.append(1.0 if refused else 0.0)

            corr, faith = _judge_answer_with_gemini(
                client=client,
                model_name=model_name,
                question=question,
                reference_answer=ref_answer,
                generated_answer=answer,
                chunks=chunks,
                should_refuse=should_refuse,
            )

            if not should_refuse:
                correctness_scores.append(corr)
            faithfulness_scores.append(faith)

            records.append(
                {
                    "pipeline": pipeline_label,
                    "question_id": qid,
                    "should_refuse": should_refuse,
                    "expected_page": expected_page if not should_refuse else "",
                    "retrieved_pages": "|".join(str(p) for p in retrieved_pages),
                    "hit_at_3": hit if hit is not None else "",
                    "mrr": round(rr, 4) if rr is not None else "",
                    "answer_correctness": round(corr, 4) if not should_refuse else "",
                    "faithfulness": round(faith, 4),
                    "refused": refused,
                    "generated_answer": answer.replace("\n", " "),
                }
            )

        summary = PipelineSummary(
            pipeline_name=pipeline_label,
            hit_rate_at_3=sum(hits) / len(hits) if hits else 0.0,
            mrr=sum(rrs) / len(rrs) if rrs else 0.0,
            answer_correctness=(
                sum(correctness_scores) / len(correctness_scores)
                if correctness_scores
                else 0.0
            ),
            faithfulness=(
                sum(faithfulness_scores) / len(faithfulness_scores)
                if faithfulness_scores
                else 0.0
            ),
            refusal_rate=(
                sum(refusal_outcomes) / len(refusal_outcomes)
                if refusal_outcomes
                else 0.0
            ),
        )
        summaries.append(summary)

        # Append summary row in results.csv for quick inspection
        records.append(
            {
                "pipeline": f"{pipeline_label} [SUMMARY]",
                "question_id": "ALL",
                "should_refuse": "",
                "expected_page": "",
                "retrieved_pages": "",
                "hit_at_3": round(summary.hit_rate_at_3, 4),
                "mrr": round(summary.mrr, 4),
                "answer_correctness": round(summary.answer_correctness, 4),
                "faithfulness": round(summary.faithfulness, 4),
                "refused": f"Refusal Rate: {summary.refusal_rate:.4f}",
                "generated_answer": "",
            }
        )

    results_df = pd.DataFrame(records)
    results_df.to_csv(results_csv_path, index=False)
    return summaries, results_df
