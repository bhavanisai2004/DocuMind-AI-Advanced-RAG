"""Reproducible retrieval & generation benchmark harness (EXP-01..EXP-07) with strict freeze guard."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
from typing import Any, Sequence

from app.evaluation.dataset import (
    DEFAULT_EVAL_DIR,
    DEFAULT_EVAL_FROZEN_PATH,
    EvaluationDatasetError,
    _canonical_questions_sha256,
    verify_dataset_integrity,
)
from app.ingestion.document_validator import _atomic_write_json
from app.preprocessing.pipeline_validator import (
    _resolve_inside_workspace,
    _resolve_workspace_root,
)
from app.rag.llm_provider import (
    GeminiOpenAIProvider,
    LLM_STATUS_INCOMPLETE_RESPONSE,
    LocalExtractiveLLMProvider,
    LLMProvider,
)
from app.rag.pipeline import (
    DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE,
    DocuMindRAGPipeline,
    RAG_STATUS_ANSWERED,
    RAG_STATUS_CITATION_VALIDATION_FAILED,
    RAG_STATUS_INSUFFICIENT_EVIDENCE,
)

DEFAULT_BENCHMARK_RESULTS_PATH = DEFAULT_EVAL_DIR / "benchmark_results.json"

BENCHMARK_EXPERIMENTS: tuple[dict[str, str], ...] = (
    {
        "experiment_id": "EXP-01",
        "label": "Fixed Chunking + Dense BGE",
        "strategy": "fixed",
        "mode": "dense",
    },
    {
        "experiment_id": "EXP-02",
        "label": "Overlap Chunking + Dense BGE",
        "strategy": "overlap",
        "mode": "dense",
    },
    {
        "experiment_id": "EXP-03",
        "label": "Recursive Chunking + Dense BGE",
        "strategy": "recursive",
        "mode": "dense",
    },
    {
        "experiment_id": "EXP-04",
        "label": "Semantic V2 Chunking + Dense BGE",
        "strategy": "semantic",
        "mode": "dense",
    },
    {
        "experiment_id": "EXP-05",
        "label": "Semantic V2 + Dense + MiniLM Rerank",
        "strategy": "semantic",
        "mode": "dense_rerank",
    },
    {
        "experiment_id": "EXP-06",
        "label": "Semantic V2 + Hybrid RRF (Dense+BM25)",
        "strategy": "semantic",
        "mode": "hybrid",
    },
    {
        "experiment_id": "EXP-07",
        "label": "Semantic V2 + Hybrid RRF + MiniLM Rerank",
        "strategy": "semantic",
        "mode": "hybrid_rerank",
    },
)

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "using",
        "was",
        "were",
        "which",
        "with",
    }
)


class EvaluationNotFrozenError(EvaluationDatasetError):
    """Raised when attempting to run benchmarks before the 50-question dataset is reviewed and frozen."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _content_tokens(text: str) -> list[str]:
    clean = re.sub(r"\[\d+(?:,\s*\d+)*\]", " ", text.lower())
    raw = re.findall(r"[a-z0-9]+(?:[._-][a-z0-9]+)*", clean)
    return [tok for tok in raw if tok not in _STOPWORDS and len(tok) > 1]


def _token_f1(prediction: str, reference: str) -> float:
    pred_toks = _content_tokens(prediction)
    ref_toks = _content_tokens(reference)
    if not pred_toks or not ref_toks:
        return 0.0
    pred_set = set(pred_toks)
    ref_set = set(ref_toks)
    overlap = len(pred_set & ref_set)
    if overlap == 0:
        return 0.0
    prec = overlap / len(pred_set)
    rec = overlap / len(ref_set)
    return round((2.0 * prec * rec) / (prec + rec), 4)


def _source_key(doc_id: str | None, page_number: int | None) -> tuple[str, int] | None:
    if not doc_id or page_number is None:
        return None
    return (str(doc_id), int(page_number))


def compute_retrieval_metrics_for_query(
    retrieved_hits: Sequence[dict[str, Any]],
    expected_sources: Sequence[dict[str, Any]],
    *,
    k: int = 5,
) -> dict[str, float]:
    """Compute Hit@1/@3/@5, Precision@K, Recall@K, and MRR@K for one answerable query."""
    expected_keys = {
        key
        for src in expected_sources
        if (key := _source_key(src.get("document_id"), src.get("page_number"))) is not None
    }
    if not expected_keys:
        return {
            "hit_at_1": 0.0,
            "hit_at_3": 0.0,
            "hit_at_5": 0.0,
            "precision_at_k": 0.0,
            "recall_at_k": 0.0,
            "mrr": 0.0,
        }

    top_hits = list(retrieved_hits[:k])
    matched_flags: list[bool] = []
    matched_expected_keys: set[tuple[str, int]] = set()
    first_match_rank: int | None = None

    for idx, hit in enumerate(top_hits, start=1):
        hkey = _source_key(hit.get("document_id"), hit.get("page_number"))
        is_match = hkey in expected_keys
        matched_flags.append(is_match)
        if is_match:
            assert hkey is not None
            matched_expected_keys.add(hkey)
            if first_match_rank is None:
                first_match_rank = idx

    hit_1 = 1.0 if any(matched_flags[:1]) else 0.0
    hit_3 = 1.0 if any(matched_flags[:3]) else 0.0
    hit_5 = 1.0 if any(matched_flags[:5]) else 0.0
    precision_k = (sum(1 for f in matched_flags if f) / len(top_hits)) if top_hits else 0.0
    recall_k = len(matched_expected_keys) / len(expected_keys)
    mrr = (1.0 / first_match_rank) if first_match_rank is not None else 0.0
    return {
        "hit_at_1": round(hit_1, 4),
        "hit_at_3": round(hit_3, 4),
        "hit_at_5": round(hit_5, 4),
        "precision_at_k": round(precision_k, 4),
        "recall_at_k": round(recall_k, 4),
        "mrr": round(mrr, 4),
    }


def compute_generation_metrics_for_query(
    *,
    answerability: str,
    grounded_status: str,
    answer_text: str,
    reference_answer: str,
    citations: Sequence[dict[str, Any]],
    supporting_evidence: Sequence[dict[str, Any]],
    expected_sources: Sequence[dict[str, Any]],
) -> dict[str, float | None]:
    """Compute deterministic abstention accuracy, citation provenance accuracy, correctness, and faithfulness."""
    expected_keys = {
        key
        for src in expected_sources
        if (key := _source_key(src.get("document_id"), src.get("page_number"))) is not None
    }
    expected_docs = {src.get("document_id") for src in expected_sources if src.get("document_id")}

    is_refusal_text = (
        DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE.lower() in answer_text.lower()
        or "insufficient information" in answer_text.lower()
        or "cannot be answered from the provided" in answer_text.lower()
        or "not present in the provided corpus" in answer_text.lower()
    )
    abstained = (
        grounded_status
        in {
            RAG_STATUS_INSUFFICIENT_EVIDENCE,
            RAG_STATUS_CITATION_VALIDATION_FAILED,
            LLM_STATUS_INCOMPLETE_RESPONSE,
        }
        or is_refusal_text
    )

    if answerability == "unanswerable":
        clean_abstention = abstained and len(citations) == 0
        return {
            "abstention_correct": 1.0 if clean_abstention else 0.0,
            "citation_accuracy": None,
            "answer_correctness": 1.0 if clean_abstention else 0.0,
            "faithfulness": 1.0 if clean_abstention else 0.0,
        }

    # Answerable question scoring
    if grounded_status != RAG_STATUS_ANSWERED or abstained or not citations:
        citation_acc = 0.0
    else:
        exact_page_matches = sum(
            1
            for c in citations
            if _source_key(c.get("document_id"), c.get("page_number")) in expected_keys
        )
        doc_matches = sum(1 for c in citations if c.get("document_id") in expected_docs)
        # Full credit for matching verified (doc, page); half credit if matching doc on neighbor boundary page
        citation_acc = round(
            ((exact_page_matches * 1.0) + ((doc_matches - exact_page_matches) * 0.5)) / len(citations),
            4,
        )

    correctness = 0.0 if abstained else _token_f1(answer_text, reference_answer)

    if abstained:
        faithfulness = 1.0 if len(citations) == 0 else 0.0
    elif not citations:
        faithfulness = 0.0
    else:
        cited_nums = {c.get("source_number") for c in citations if c.get("source_number") is not None}
        cited_text = " ".join(
            str(ev.get("full_text", ""))
            for ev in supporting_evidence
            if not cited_nums or ev.get("source_number") in cited_nums or ev.get("is_cited")
        )
        ans_toks = set(_content_tokens(answer_text))
        ctx_toks = set(_content_tokens(cited_text))
        faithfulness = round(len(ans_toks & ctx_toks) / len(ans_toks), 4) if ans_toks and ctx_toks else 0.0

    return {
        "abstention_correct": None,
        "citation_accuracy": citation_acc,
        "answer_correctness": correctness,
        "faithfulness": faithfulness,
    }


def _mean_or_zero(values: Sequence[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def _p95(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))
    return round(ordered[idx], 2)


def aggregate_experiment_records(
    *,
    experiment_id: str,
    label: str,
    strategy: str,
    mode: str,
    split: str,
    per_query_records: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate query-level retrieval, generation, latency, and token metrics into one summary row."""
    ans_rows = [r for r in per_query_records if r["answerability"] == "answerable"]
    unans_rows = [r for r in per_query_records if r["answerability"] == "unanswerable"]

    ret_lat = [float(r["retrieval_ms"]) for r in per_query_records]
    gen_lat = [float(r["generation_ms"]) for r in per_query_records]
    tot_lat = [float(r["total_ms"]) for r in per_query_records]

    total_prompt = sum(int((r.get("token_usage") or {}).get("prompt_tokens") or 0) for r in per_query_records)
    total_completion = sum(
        int((r.get("token_usage") or {}).get("completion_tokens") or 0) for r in per_query_records
    )
    total_toks = sum(int((r.get("token_usage") or {}).get("total_tokens") or 0) for r in per_query_records)

    return {
        "experiment_id": experiment_id,
        "label": label,
        "strategy": strategy,
        "mode": mode,
        "split": split,
        "question_count": len(per_query_records),
        "answerable_count": len(ans_rows),
        "unanswerable_count": len(unans_rows),
        "hit_rate_at_1": _mean_or_zero([r["retrieval"]["hit_at_1"] for r in ans_rows]),
        "hit_rate_at_3": _mean_or_zero([r["retrieval"]["hit_at_3"] for r in ans_rows]),
        "hit_rate_at_5": _mean_or_zero([r["retrieval"]["hit_at_5"] for r in ans_rows]),
        "precision_at_k": _mean_or_zero([r["retrieval"]["precision_at_k"] for r in ans_rows]),
        "recall_at_k": _mean_or_zero([r["retrieval"]["recall_at_k"] for r in ans_rows]),
        "mrr": _mean_or_zero([r["retrieval"]["mrr"] for r in ans_rows]),
        "abstention_accuracy": _mean_or_zero(
            [float(r["generation"]["abstention_correct"]) for r in unans_rows]
        ),
        "citation_accuracy": _mean_or_zero(
            [float(r["generation"]["citation_accuracy"]) for r in ans_rows]
        ),
        "answer_correctness": _mean_or_zero(
            [float(r["generation"]["answer_correctness"]) for r in per_query_records]
        ),
        "faithfulness": _mean_or_zero(
            [float(r["generation"]["faithfulness"]) for r in per_query_records]
        ),
        "mean_retrieval_ms": round(_mean_or_zero(ret_lat), 2),
        "mean_generation_ms": round(_mean_or_zero(gen_lat), 2),
        "mean_total_ms": round(_mean_or_zero(tot_lat), 2),
        "p95_total_ms": _p95(tot_lat),
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_completion,
        "total_tokens": total_toks,
    }


def load_and_verify_frozen_dataset(
    *,
    workspace_root: Path | None = None,
    frozen_path: Path | None = None,
    preprocessed_pages_path: Path | None = None,
) -> dict[str, Any]:
    """Load the approved & frozen evaluation dataset; fail closed if unapproved or unfrozen."""
    root = _resolve_workspace_root(workspace_root)
    target = (
        frozen_path
        if frozen_path is not None
        else _resolve_inside_workspace(DEFAULT_EVAL_FROZEN_PATH, root, label="frozen dataset")
    )
    if not target.is_file():
        raise EvaluationNotFrozenError(
            "Cannot run benchmarks: approved & frozen dataset not found at "
            f"'{DEFAULT_EVAL_FROZEN_PATH}'. Complete manual review of all 50 questions and freeze first."
        )

    dataset = json.loads(target.read_text(encoding="utf-8"))
    if not dataset.get("frozen") or dataset.get("verification_status") != "APPROVED_AND_FROZEN":
        raise EvaluationNotFrozenError(
            "Evaluation dataset file is not marked frozen/APPROVED_AND_FROZEN."
        )

    expected_sha = dataset.get("dataset_sha256")
    actual_sha = _canonical_questions_sha256(dataset.get("questions", []))
    if expected_sha != actual_sha:
        raise EvaluationNotFrozenError(
            "Frozen evaluation dataset SHA-256 checksum mismatch; dataset appears altered after freeze."
        )

    verify_dataset_integrity(
        dataset,
        workspace_root=root,
        preprocessed_pages_path=preprocessed_pages_path,
        require_all_approved=True,
    )
    return dataset


def select_best_development_experiment(dev_summaries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Select the single best configuration exclusively from development-split results."""
    if not dev_summaries:
        raise ValueError("dev_summaries cannot be empty.")
    return max(
        dev_summaries,
        key=lambda row: (
            float(row.get("hit_rate_at_5", 0.0)),
            float(row.get("mrr", 0.0)),
            float(row.get("abstention_accuracy", 0.0)),
            float(row.get("citation_accuracy", 0.0)),
            -float(row.get("mean_total_ms", 0.0)),
        ),
    )


def evaluate_experiment_on_split(
    pipeline: Any,
    questions: Sequence[dict[str, Any]],
    *,
    experiment_id: str,
    label: str,
    strategy: str,
    mode: str,
    split: str,
    top_k: int = 5,
    llm_provider: LLMProvider | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run one configured experiment over the target split and collect real metrics."""
    per_query: list[dict[str, Any]] = []
    for item in questions:
        if item.get("split") != split:
            continue
        rag_res = pipeline.ask(
            item["question"],
            strategy=strategy,
            mode=mode,
            top_k=top_k,
            llm_provider=llm_provider,
        )
        res_dict = rag_res.to_dict() if hasattr(rag_res, "to_dict") else dict(rag_res)
        evidence = res_dict.get("supporting_evidence", [])
        citations = res_dict.get("citations", [])

        ret_metrics = (
            compute_retrieval_metrics_for_query(
                evidence,
                item.get("expected_sources", []),
                k=top_k,
            )
            if item["answerability"] == "answerable"
            else {"hit_at_1": 0.0, "hit_at_3": 0.0, "hit_at_5": 0.0, "precision_at_k": 0.0, "recall_at_k": 0.0, "mrr": 0.0}
        )
        gen_metrics = compute_generation_metrics_for_query(
            answerability=item["answerability"],
            grounded_status=res_dict.get("grounded_status", ""),
            answer_text=res_dict.get("answer_text", ""),
            reference_answer=item["reference_answer"],
            citations=citations,
            supporting_evidence=evidence,
            expected_sources=item.get("expected_sources", []),
        )
        lat = res_dict.get("latency", {})
        per_query.append(
            {
                "question_id": item["question_id"],
                "category": item["category"],
                "answerability": item["answerability"],
                "grounded_status": res_dict.get("grounded_status"),
                "finish_reason": res_dict.get("finish_reason"),
                "token_usage": res_dict.get("token_usage"),
                "retrieval_ms": float(lat.get("retrieval_ms", 0.0)),
                "generation_ms": float(lat.get("generation_ms", 0.0)),
                "total_ms": float(lat.get("total_ms", 0.0)),
                "retrieval": ret_metrics,
                "generation": gen_metrics,
                "cited_sources": [
                    {
                        "source_number": c.get("source_number"),
                        "document_id": c.get("document_id"),
                        "page_number": c.get("page_number"),
                    }
                    for c in citations
                ],
            }
        )

    summary = aggregate_experiment_records(
        experiment_id=experiment_id,
        label=label,
        strategy=strategy,
        mode=mode,
        split=split,
        per_query_records=per_query,
    )
    return summary, per_query


def run_benchmark_suite(
    *,
    pipeline: Any | None = None,
    workspace_root: Path | None = None,
    frozen_path: Path | None = None,
    preprocessed_pages_path: Path | None = None,
    output_path: Path | None = None,
    top_k: int = 5,
    llm_mode: str = "local",
    allow_external_llm: bool = False,
    allow_external_corpus: bool = False,
) -> dict[str, Any]:
    """Execute EXP-01..EXP-07 on development, select winner, then run single held-out evaluation."""
    root = _resolve_workspace_root(workspace_root)
    frozen_dataset = load_and_verify_frozen_dataset(
        workspace_root=root,
        frozen_path=frozen_path,
        preprocessed_pages_path=preprocessed_pages_path,
    )

    if llm_mode == "gemini":
        provider: LLMProvider = GeminiOpenAIProvider(
            allow_external_api=allow_external_llm,
            allow_real_corpus_transmission=allow_external_corpus,
        )
    else:
        provider = LocalExtractiveLLMProvider()

    owns_pipe = pipeline is None
    active_pipe = pipeline if pipeline is not None else DocuMindRAGPipeline(llm_provider=provider)
    try:
        questions = frozen_dataset["questions"]
        dev_rows: list[dict[str, Any]] = []
        dev_details: dict[str, list[dict[str, Any]]] = {}

        for spec in BENCHMARK_EXPERIMENTS:
            summary, records = evaluate_experiment_on_split(
                active_pipe,
                questions,
                experiment_id=spec["experiment_id"],
                label=spec["label"],
                strategy=spec["strategy"],
                mode=spec["mode"],
                split="development",
                top_k=top_k,
                llm_provider=provider,
            )
            dev_rows.append(summary)
            dev_details[spec["experiment_id"]] = records

        winner = select_best_development_experiment(dev_rows)
        held_summary, held_records = evaluate_experiment_on_split(
            active_pipe,
            questions,
            experiment_id=f"{winner['experiment_id']}-HELD-OUT",
            label=f"Held-Out ({winner['label']})",
            strategy=winner["strategy"],
            mode=winner["mode"],
            split="held_out",
            top_k=top_k,
            llm_provider=provider,
        )
    finally:
        if owns_pipe and hasattr(active_pipe, "close"):
            active_pipe.close()

    results_payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "executed_at_utc": _utc_now_iso(),
        "dataset_id": frozen_dataset.get("dataset_id"),
        "dataset_sha256": frozen_dataset.get("dataset_sha256"),
        "llm_provider": {
            "provider_id": provider.metadata.provider_id,
            "model_id": provider.metadata.model_id,
            "llm_mode": llm_mode,
        },
        "top_k": top_k,
        "selected_development_config": {
            "experiment_id": winner["experiment_id"],
            "strategy": winner["strategy"],
            "mode": winner["mode"],
            "development_hit_rate_at_5": winner["hit_rate_at_5"],
            "development_mrr": winner["mrr"],
        },
        "development_experiments": dev_rows,
        "held_out_evaluation": held_summary,
        "held_out_query_records": held_records,
        "development_query_records": dev_details,
    }

    target = _resolve_inside_workspace(
        output_path if output_path is not None else DEFAULT_BENCHMARK_RESULTS_PATH,
        root,
        label="benchmark results",
    )
    _atomic_write_json(results_payload, target)
    return results_payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run DocuMind AI EXP-01..EXP-07 benchmark suite.")
    parser.add_argument("--top-k", type=int, default=5, help="Top-K retrieval depth.")
    parser.add_argument("--llm-mode", choices=("local", "gemini"), default="local")
    parser.add_argument("--allow-external-llm", action="store_true")
    parser.add_argument("--allow-external-corpus", action="store_true")
    args = parser.parse_args(argv)

    payload = run_benchmark_suite(
        top_k=args.top_k,
        llm_mode=args.llm_mode,
        allow_external_llm=args.allow_external_llm,
        allow_external_corpus=args.allow_external_corpus,
    )
    print(
        json.dumps(
            {
                "selected_development_config": payload["selected_development_config"],
                "held_out_evaluation": payload["held_out_evaluation"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
