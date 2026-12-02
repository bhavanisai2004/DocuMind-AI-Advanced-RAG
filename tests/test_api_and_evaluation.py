"""Tests for Task 2/3 schemas/UI configs, Task 4 50-question dataset, and Task 5 benchmark harness."""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
import py_compile
import tempfile
import unittest

from app.api.schemas import (
    ChatRequest,
    HealthResponse,
    PlaygroundCompareRequest,
    ReviewStatusUpdateRequest,
    SearchRequest,
)
from app.evaluation.benchmark import (
    EvaluationNotFrozenError,
    aggregate_experiment_records,
    compute_generation_metrics_for_query,
    compute_retrieval_metrics_for_query,
    run_benchmark_suite,
    select_best_development_experiment,
)
from app.evaluation.dataset import (
    DEFAULT_EVAL_DRAFT_PATH,
    DEFAULT_EVAL_FROZEN_PATH,
    DatasetAlreadyFrozenError,
    EvaluationDatasetError,
    EXCLUDED_SMOKE_TEST_QUERIES,
    build_draft_evaluation_dataset,
    freeze_evaluation_dataset,
    update_question_review_status,
    verify_dataset_integrity,
)
from app.rag.pipeline import (
    RAG_STATUS_ANSWERED,
    RAG_STATUS_INSUFFICIENT_EVIDENCE,
)


class _StubResult:
    def __init__(self, payload: dict):
        self._payload = payload

    def to_dict(self) -> dict:
        return self._payload


class _FakePipelineForBenchmark:
    """In-memory deterministic RAG stub for verifying dev-selection & held-out benchmark isolation."""

    def __init__(self, expected_lookup: dict[str, list[dict]]) -> None:
        self.expected_lookup = expected_lookup
        self.calls: list[tuple[str, str, str]] = []

    def close(self) -> None:
        pass

    def ask(
        self,
        question: str,
        *,
        strategy: str = "semantic",
        mode: str = "hybrid",
        top_k: int = 5,
        **_kwargs,
    ) -> _StubResult:
        self.calls.append((question, strategy, mode))
        sources = self.expected_lookup.get(question, [])
        if not sources:
            return _StubResult(
                {
                    "grounded_status": RAG_STATUS_INSUFFICIENT_EVIDENCE,
                    "answer_text": "Insufficient information in the provided documents to answer this question.",
                    "citations": [],
                    "supporting_evidence": [],
                    "finish_reason": "stop",
                    "token_usage": {"prompt_tokens": 50, "completion_tokens": 12, "total_tokens": 62},
                    "latency": {"retrieval_ms": 10.0, "generation_ms": 5.0, "total_ms": 15.0},
                }
            )

        src = sources[0]
        good_mode = strategy == "semantic" and mode == "hybrid_rerank"
        hit_doc = src["document_id"] if good_mode else "wrong_doc"
        hit_page = src["page_number"] if good_mode else 999
        snippet = src["evidence_span"] if good_mode else "unrelated distracting snippet"
        citations = (
            [
                {
                    "source_number": 1,
                    "document_id": hit_doc,
                    "page_number": hit_page,
                }
            ]
            if good_mode
            else []
        )
        return _StubResult(
            {
                "grounded_status": RAG_STATUS_ANSWERED if good_mode else RAG_STATUS_INSUFFICIENT_EVIDENCE,
                "answer_text": f"Grounded answer referencing {snippet} [1]" if good_mode else "Insufficient evidence.",
                "citations": citations,
                "supporting_evidence": [
                    {
                        "source_number": 1,
                        "rank": 1,
                        "document_id": hit_doc,
                        "page_number": hit_page,
                        "is_cited": good_mode,
                        "full_text": snippet,
                    }
                ],
                "finish_reason": "stop",
                "token_usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
                "latency": {
                    "retrieval_ms": 12.0 if good_mode else 25.0,
                    "generation_ms": 40.0,
                    "total_ms": 52.0 if good_mode else 65.0,
                },
            }
        )


class TestApiAndEvaluation(unittest.TestCase):
    """Verify API schemas/syntax, UI theme, 50-question draft integrity, freeze gate, and metrics."""

    def test_01_api_pydantic_schemas_and_module_contracts(self) -> None:
        s_req = SearchRequest(query="transformer positional encoding")
        self.assertEqual(s_req.strategy, "semantic")
        self.assertEqual(s_req.mode, "hybrid")

        c_req = ChatRequest(question="What is BERT MLM?")
        self.assertFalse(c_req.allow_external_llm)
        self.assertFalse(c_req.allow_external_corpus)

        pg_req = PlaygroundCompareRequest(query="Compare BM25 and dense retrieval")
        self.assertEqual(len(pg_req.modes), 5)

        rv_req = ReviewStatusUpdateRequest(
            question_id="EVAL-001", manual_verification_status="APPROVED"
        )
        self.assertFalse(rv_req.freeze_if_all_approved)

        # Syntax check FastAPI backend & Streamlit frontend files cleanly
        api_main = Path("app/api/main.py")
        fe_app = Path("frontend/app.py")
        py_compile.compile(str(api_main), doraise=True)
        py_compile.compile(str(fe_app), doraise=True)

        source_text = api_main.read_text(encoding="utf-8")
        tree = ast.parse(source_text)
        fn_names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        for expected_fn in (
            "get_health",
            "get_documents",
            "get_configurations",
            "post_search",
            "post_playground_compare",
            "post_chat",
            "get_benchmarks",
            "get_evaluation_dataset",
            "post_evaluation_review",
        ):
            self.assertIn(expected_fn, fn_names)

        # Verify Streamlit light theme config
        st_cfg = Path(".streamlit/config.toml").read_text(encoding="utf-8")
        self.assertIn('base = "light"', st_cfg)

        # If FastAPI already installed in environment, verify app creation and schema routes live too
        if importlib.util.find_spec("fastapi") is not None:
            from fastapi.testclient import TestClient
            from app.api.main import BackendState, create_app

            app = create_app(custom_state=BackendState())
            route_paths = {getattr(r, "path", None) for r in app.routes}
            for req_route in ("/health", "/documents", "/configurations", "/search", "/chat", "/benchmarks"):
                self.assertIn(req_route, route_paths)
            self.assertTrue(callable(TestClient))

        h = HealthResponse(
            status="ok",
            service="documind-api",
            qdrant_ready=True,
            bm25_ready=True,
            collections={"documind_semantic": 1378},
            total_vectors=3675,
            total_documents=10,
            total_pages=224,
            llm_status={},
            reranker_status={},
            memory_metrics={},
        )
        self.assertEqual(h.total_vectors, 3675)

    def test_02_draft_50_questions_counts_smoke_exclusion_and_verbatim_spans(self) -> None:
        draft_path = Path(DEFAULT_EVAL_DRAFT_PATH)
        self.assertTrue(draft_path.is_file())
        draft = json.loads(draft_path.read_text(encoding="utf-8"))
        self.assertFalse(draft.get("frozen"))
        self.assertEqual(draft.get("verification_status"), "PENDING_MANUAL_REVIEW")

        summary = verify_dataset_integrity(draft, require_all_approved=False)
        self.assertEqual(summary["total_questions"], 50)
        self.assertEqual(summary["split_counts"], {"development": 20, "held_out": 30})
        self.assertEqual(
            summary["category_counts"],
            {
                "comparison": 10,
                "conceptual": 10,
                "factual": 15,
                "multi_document": 5,
                "unanswerable": 10,
            },
        )
        self.assertGreater(len(EXCLUDED_SMOKE_TEST_QUERIES), 5)
        self.assertFalse(summary["ready_to_freeze"])

    def test_03_freeze_guard_blocks_premature_freeze_and_unfrozen_benchmark(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Isolated copy of preprocessed_pages isn't required if omitted (None skips disk lookup),
            # but we can create a minimal pages JSONL or omit it cleanly. Wait: build_draft skips
            # pages_map check cleanly if file is absent inside isolated temp workspace.
            draft_p = build_draft_evaluation_dataset(workspace_root=root)
            self.assertTrue(draft_p.is_file())

            # Cannot freeze before all 50 are approved
            with self.assertRaises(EvaluationDatasetError):
                freeze_evaluation_dataset(workspace_root=root)

            # Cannot benchmark before freeze
            with self.assertRaises(EvaluationNotFrozenError):
                run_benchmark_suite(workspace_root=root, pipeline=_FakePipelineForBenchmark({}))

            # Approve 49/50 -> still cannot freeze
            for i in range(1, 50):
                upd = update_question_review_status(
                    question_id=f"EVAL-{i:03d}",
                    manual_verification_status="APPROVED",
                    reviewer_notes="Verified OK",
                    freeze_if_all_approved=True,
                    workspace_root=root,
                )
                self.assertFalse(upd["frozen"])

            self.assertFalse((root / DEFAULT_EVAL_FROZEN_PATH).exists())

            # Approve 50th with freeze_if_all_approved=True -> freezes cleanly with SHA-256
            upd_last = update_question_review_status(
                question_id="EVAL-050",
                manual_verification_status="APPROVED",
                reviewer_notes="Final 50th approved",
                freeze_if_all_approved=True,
                workspace_root=root,
            )
            self.assertTrue(upd_last["frozen"])
            self.assertTrue((root / DEFAULT_EVAL_FROZEN_PATH).is_file())

            # Further mutations must fail closed once frozen
            with self.assertRaises(DatasetAlreadyFrozenError):
                update_question_review_status(
                    question_id="EVAL-001",
                    manual_verification_status="NEEDS_EDIT",
                    workspace_root=root,
                )

    def test_04_retrieval_generation_metrics_and_dev_heldout_separation(self) -> None:
        ret = compute_retrieval_metrics_for_query(
            [
                {"document_id": "d_other", "page_number": 1},
                {"document_id": "d1", "page_number": 3},
                {"document_id": "d2", "page_number": 5},
            ],
            [
                {"document_id": "d1", "page_number": 3},
                {"document_id": "d2", "page_number": 5},
            ],
            k=5,
        )
        self.assertEqual(ret["hit_at_1"], 0.0)
        self.assertEqual(ret["hit_at_3"], 1.0)
        self.assertEqual(ret["hit_at_5"], 1.0)
        self.assertEqual(ret["recall_at_k"], 1.0)
        self.assertAlmostEqual(ret["mrr"], 0.5, places=4)
        self.assertAlmostEqual(ret["precision_at_k"], 2.0 / 3.0, places=4)

        gen_ans = compute_generation_metrics_for_query(
            answerability="answerable",
            grounded_status=RAG_STATUS_ANSWERED,
            answer_text="The encoder stacks six layers with dimension 512 [1].",
            reference_answer="The encoder has 6 layers with output dimension 512.",
            citations=[{"source_number": 1, "document_id": "d1", "page_number": 3}],
            supporting_evidence=[
                {
                    "source_number": 1,
                    "is_cited": True,
                    "full_text": "The encoder stack has six layers and outputs dimension 512.",
                }
            ],
            expected_sources=[{"document_id": "d1", "page_number": 3}],
        )
        self.assertEqual(gen_ans["citation_accuracy"], 1.0)
        self.assertGreater(gen_ans["answer_correctness"], 0.5)
        self.assertGreater(gen_ans["faithfulness"], 0.7)

        gen_unans = compute_generation_metrics_for_query(
            answerability="unanswerable",
            grounded_status=RAG_STATUS_INSUFFICIENT_EVIDENCE,
            answer_text="Insufficient information in the provided documents to answer this question.",
            reference_answer="Not in corpus.",
            citations=[],
            supporting_evidence=[],
            expected_sources=[],
        )
        self.assertEqual(gen_unans["abstention_correct"], 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            draft_p = build_draft_evaluation_dataset(workspace_root=root)
            draft = json.loads(draft_p.read_text(encoding="utf-8"))
            expected_lookup = {
                q["question"]: q["expected_sources"] for q in draft["questions"]
            }
            for i in range(1, 51):
                update_question_review_status(
                    question_id=f"EVAL-{i:03d}",
                    manual_verification_status="APPROVED",
                    freeze_if_all_approved=(i == 50),
                    workspace_root=root,
                )

            fake_pipe = _FakePipelineForBenchmark(expected_lookup)
            results = run_benchmark_suite(pipeline=fake_pipe, workspace_root=root)

            # 7 experiments * 20 dev + 1 winning experiment * 30 held-out = 170 queries
            self.assertEqual(len(fake_pipe.calls), 170)
            self.assertEqual(len(results["development_experiments"]), 7)
            self.assertEqual(results["selected_development_config"]["experiment_id"], "EXP-07")
            self.assertEqual(results["held_out_evaluation"]["question_count"], 30)
            self.assertEqual(results["held_out_evaluation"]["hit_rate_at_1"], 1.0)
            self.assertEqual(results["held_out_evaluation"]["abstention_accuracy"], 1.0)
            self.assertEqual(results["held_out_evaluation"]["citation_accuracy"], 1.0)

            winner = select_best_development_experiment(results["development_experiments"])
            self.assertEqual(winner["experiment_id"], "EXP-07")

            agg = aggregate_experiment_records(
                experiment_id="EXP-X",
                label="Check",
                strategy="semantic",
                mode="hybrid_rerank",
                split="held_out",
                per_query_records=results["held_out_query_records"],
            )
            self.assertEqual(agg["total_tokens"], 30 * 150 - (6 * (150 - 62)))

    def test_05_live_fastapi_lifespan_metadata_and_multithreaded_chat_search(self) -> None:
        from fastapi.testclient import TestClient
        from app.api.main import BackendState, create_app

        app = create_app(custom_state=BackendState())
        with TestClient(app) as client:
            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            h_json = health.json()
            self.assertEqual(h_json["total_documents"], 10)
            self.assertEqual(h_json["total_pages"], 224)
            self.assertEqual(h_json["total_vectors"], 3675)

            docs = client.get("/documents").json()["documents"]
            self.assertEqual(len(docs), 10)
            self.assertEqual(sum(d["page_count"] for d in docs), 224)
            self.assertEqual(sum(d["unresolved_warnings_count"] for d in docs), 5)
            self.assertTrue(all(d["cleaned_words"] > 0 for d in docs))

            # Verify all 5 retrieval modes across FastAPI worker threads
            pg = client.post(
                "/playground/compare",
                json={
                    "query": "What is dense passage retrieval?",
                    "strategy": "semantic",
                    "top_k": 5,
                    "modes": ["dense", "bm25", "dense_rerank", "hybrid", "hybrid_rerank"],
                },
            )
            self.assertEqual(pg.status_code, 200)
            self.assertEqual(len(pg.json()["results_by_mode"]), 5)

            # Verify filtered KB search
            kb = client.post(
                "/search",
                json={
                    "query": "multi-head attention",
                    "strategy": "semantic",
                    "mode": "hybrid_rerank",
                    "top_k": 3,
                    "document_id": "doc_1706_03762v7_ef0e5369",
                },
            )
            self.assertEqual(kb.status_code, 200)
            self.assertEqual(len(kb.json()["hits"]), 3)

            # Verify local fallback answers across worker threads (including "what is ml" & abbreviation expansion)
            from app.rag.conversation import expand_query_abbreviations

            self.assertEqual(expand_query_abbreviations("What is RAGAS?"), "What is RAGAS?")
            self.assertIn("machine learning", expand_query_abbreviations("What is ML?"))

            for q in ("what is ml", "What is machine learning?", "What is RAG?", "What is multi-head attention?", "What is the difference between BERT and Sentence-BERT?"):
                resp = client.post(
                    "/chat",
                    json={
                        "question": q,
                        "strategy": "semantic",
                        "mode": "hybrid_rerank",
                        "top_k": 5,
                        "llm_mode": "local",
                    },
                )
                self.assertEqual(resp.status_code, 200, f"{q}: {resp.text}")
                payload = resp.json()
                self.assertEqual(payload["grounded_status"], RAG_STATUS_ANSWERED)
                self.assertTrue(payload["citations"])


if __name__ == "__main__":
    unittest.main()
