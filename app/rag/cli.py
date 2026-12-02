"""Interactive and single-shot CLI for DocuMind AI advanced 5-mode RAG QA."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from app.embeddings.fastembed_provider import get_process_memory_metrics
from app.preprocessing.pipeline_validator import _configure_utf8_streams
from app.rag.bm25_retriever import BM25StoreManager
from app.rag.conversation import ConversationSession
from app.rag.llm_provider import (
    GeminiOpenAIProvider,
    LLMError,
    LocalExtractiveLLMProvider,
)
from app.rag.pipeline import DocuMindRAGPipeline
from app.rag.reranker import (
    DEFAULT_RERANK_CANDIDATE_K,
    FastEmbedCrossEncoderReranker,
    RerankerError,
)
from app.rag.retriever import (
    DEFAULT_BM25_CANDIDATE_K,
    DEFAULT_DENSE_CANDIDATE_K,
    DEFAULT_RETRIEVAL_MODE,
    DEFAULT_RRF_K,
    DEFAULT_STRATEGY_ALIAS,
    DEFAULT_TOP_K,
    RetrieverError,
    VALID_RETRIEVAL_MODES,
)

_HELP_TEXT = """Interactive commands:
  /strategy <fixed|overlap|recursive|semantic>      Switch chunking collection
  /mode <dense|bm25|dense_rerank|hybrid|hybrid_rerank>  Switch retrieval mode
  /top-k <1..20>                                    Change final retrieved passages count
  /doc <document_id|all>                            Filter by document_id or clear filter
  /list-docs                                        List available corpus documents
  /history                                          Show session conversation turns
  /clear                                            Reset session conversation history
  /help                                             Show commands
  /exit                                             Quit interactive session"""


def run_smoke_suite(pipeline: DocuMindRAGPipeline) -> dict[str, Any]:
    """Run non-evaluation development smoke queries across dense, BM25, hybrid, and follow-ups."""
    single_cases = [
        {
            "case_id": "SMOKE_DENSE_SEMANTIC",
            "classification": "SYNTHETIC_SMOKE_TEST_QUERY",
            "exclude_from_held_out_eval": True,
            "question": "What is scaled dot-product attention in transformers?",
            "strategy": "semantic",
            "mode": "dense",
            "top_k": 5,
            "document_id": None,
        },
        {
            "case_id": "SMOKE_BM25_SEMANTIC",
            "classification": "SYNTHETIC_SMOKE_TEST_QUERY",
            "exclude_from_held_out_eval": True,
            "question": "How does BM25 compare against dense passage retrieval?",
            "strategy": "semantic",
            "mode": "bm25",
            "top_k": 5,
            "document_id": None,
        },
        {
            "case_id": "SMOKE_HYBRID_RECURSIVE",
            "classification": "SYNTHETIC_SMOKE_TEST_QUERY",
            "exclude_from_held_out_eval": True,
            "question": "What quality aspects does RAGAS evaluate?",
            "strategy": "recursive",
            "mode": "hybrid",
            "top_k": 5,
            "document_id": None,
        },
        {
            "case_id": "SMOKE_HYBRID_OVERLAP_FILTERED",
            "classification": "SYNTHETIC_SMOKE_TEST_QUERY",
            "exclude_from_held_out_eval": True,
            "question": "How is Sentence-BERT trained using siamese networks?",
            "strategy": "overlap",
            "mode": "hybrid",
            "top_k": 5,
            "document_id": "doc_d19_1410_bcc46116",
        },
        {
            "case_id": "SMOKE_UNANSWERABLE_OOD_HYBRID",
            "classification": "SYNTHETIC_SMOKE_TEST_QUERY",
            "exclude_from_held_out_eval": True,
            "question": "What was Apple quarterly iPhone revenue in Q4 2025?",
            "strategy": "semantic",
            "mode": "hybrid",
            "top_k": 5,
            "document_id": None,
        },
        {
            "case_id": "SMOKE_UNANSWERABLE_ADVERSARIAL_HYBRID",
            "classification": "SYNTHETIC_SMOKE_TEST_QUERY",
            "exclude_from_held_out_eval": True,
            "question": "What accuracy did Sentence-BERT achieve on ImageNet object detection with YOLOv8?",
            "strategy": "semantic",
            "mode": "hybrid",
            "top_k": 5,
            "document_id": None,
        },
    ]

    reranker_probe = FastEmbedCrossEncoderReranker(local_files_only=True)
    reranker_ready = reranker_probe.is_model_cached()
    if reranker_ready:
        single_cases.extend(
            [
                {
                    "case_id": "SMOKE_DENSE_RERANK_SEMANTIC",
                    "classification": "SYNTHETIC_SMOKE_TEST_QUERY",
                    "exclude_from_held_out_eval": True,
                    "question": "What is scaled dot-product attention in transformers?",
                    "strategy": "semantic",
                    "mode": "dense_rerank",
                    "top_k": 5,
                    "document_id": None,
                },
                {
                    "case_id": "SMOKE_HYBRID_RERANK_SEMANTIC",
                    "classification": "SYNTHETIC_SMOKE_TEST_QUERY",
                    "exclude_from_held_out_eval": True,
                    "question": "How do bi-encoders improve dense passage retrieval compared to BM25?",
                    "strategy": "semantic",
                    "mode": "hybrid_rerank",
                    "top_k": 5,
                    "document_id": None,
                },
                {
                    "case_id": "SMOKE_UNANSWERABLE_ADVERSARIAL_RERANK",
                    "classification": "SYNTHETIC_SMOKE_TEST_QUERY",
                    "exclude_from_held_out_eval": True,
                    "question": "What accuracy did Sentence-BERT achieve on ImageNet object detection with YOLOv8?",
                    "strategy": "semantic",
                    "mode": "hybrid_rerank",
                    "top_k": 5,
                    "document_id": None,
                },
            ]
        )

    results: list[dict[str, Any]] = []
    for case in single_cases:
        res = pipeline.ask(
            case["question"],
            strategy=case["strategy"],
            mode=case["mode"],
            top_k=case["top_k"],
            document_id=case["document_id"],
        )
        results.append(
            {
                "case_id": case["case_id"],
                "classification": case["classification"],
                "exclude_from_held_out_eval": case["exclude_from_held_out_eval"],
                "result": res.to_dict(),
            }
        )

    conv_mode = "hybrid_rerank" if reranker_ready else "hybrid"
    conv = ConversationSession()
    turn1 = pipeline.ask(
        "What is Multi-Head Attention in transformers?",
        strategy="semantic",
        mode=conv_mode,
        top_k=5,
        conversation=conv,
    )
    turn2 = pipeline.ask(
        "Why is it beneficial compared to single attention?",
        strategy="semantic",
        mode=conv_mode,
        top_k=5,
        conversation=conv,
    )

    return {
        "classification": "DEVELOPMENT_SMOKE_TEST_EXCLUDE_FROM_EVAL",
        "llm_status": pipeline.llm_resolution_status,
        "reranker_status": {
            "model_id": reranker_probe.metadata.model_id,
            "cached_locally": reranker_ready,
            "local_files_only": True,
            "execution_ready": reranker_ready,
        },
        "single_turn_results": results,
        "conversation_smoke_test": {
            "session_id": conv.session_id,
            "turns": [turn1.to_dict(), turn2.to_dict()],
        },
        "memory_metrics": get_process_memory_metrics(),
    }


def run_interactive_cli(
    pipeline: DocuMindRAGPipeline,
    *,
    initial_strategy: str = DEFAULT_STRATEGY_ALIAS,
    initial_mode: str = DEFAULT_RETRIEVAL_MODE,
    initial_top_k: int = DEFAULT_TOP_K,
    initial_document_id: str | None = None,
) -> int:
    """Start an interactive multi-turn Q&A session across all 5 retrieval modes."""
    strategy = initial_strategy
    mode = initial_mode
    top_k = initial_top_k
    document_id = initial_document_id
    session = ConversationSession()

    print("DocuMind AI — Advanced RAG Interactive QA (type /help for commands, /exit to quit)")
    print(f"Active strategy={strategy}, mode={mode}, top_k={top_k}, document_id={document_id or 'ALL'}")

    while True:
        try:
            raw = input("\ndocumind> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting DocuMind AI.")
            return 0
        if not raw:
            continue

        if raw.startswith("/"):
            parts = raw.split(maxsplit=1)
            cmd = parts[0].lower()
            arg = parts[1].strip() if len(parts) > 1 else ""
            if cmd in ("/exit", "/quit"):
                print("Goodbye.")
                return 0
            if cmd == "/help":
                print(_HELP_TEXT)
            elif cmd == "/strategy":
                try:
                    entry = pipeline.retriever.resolve_strategy(arg)
                    strategy = arg
                    print(f"Switched to strategy={strategy} ({entry.qdrant_collection_name}).")
                except RetrieverError as exc:
                    print(f"Error: {exc}")
            elif cmd == "/mode":
                if arg not in VALID_RETRIEVAL_MODES:
                    print(f"Error: Unknown mode {arg!r}; allowed: {VALID_RETRIEVAL_MODES}")
                else:
                    mode = arg
                    print(f"Switched to mode={mode}.")
            elif cmd == "/top-k":
                try:
                    val = int(arg)
                    if not (1 <= val <= 20):
                        raise ValueError("top-k must be between 1 and 20")
                    top_k = val
                    print(f"Updated top_k={top_k}.")
                except ValueError as exc:
                    print(f"Error: {exc}")
            elif cmd == "/doc":
                document_id = None if (not arg or arg.lower() == "all") else arg
                print(f"Updated document filter: {document_id or 'ALL'}.")
            elif cmd == "/list-docs":
                for doc in pipeline.retriever.list_documents():
                    print(f"  {doc['document_id']} | {doc['title']} ({doc['filename']})")
            elif cmd == "/history":
                if not session.turns:
                    print("No conversation turns yet.")
                else:
                    for t in session.turns:
                        print(f"  Turn {t.turn_index} [{t.grounded_status}]: Q={t.question}")
            elif cmd == "/clear":
                session.clear()
                print("Cleared conversation history.")
            else:
                print(f"Unknown command {cmd!r}. Type /help for commands.")
            continue

        try:
            ans = pipeline.ask(
                raw,
                strategy=strategy,
                mode=mode,
                top_k=top_k,
                document_id=document_id,
                conversation=session,
            )
            print("")
            print(ans.format_human())
        except (RetrieverError, RerankerError, LLMError, ValueError) as exc:
            print(f"Error: {exc}")


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_streams()
    parser = argparse.ArgumentParser(
        prog="python -m app.rag.cli",
        description="DocuMind AI Advanced 5-Mode RAG CLI.",
    )
    parser.add_argument("--question", type=str, help="Ask a single grounded question.")
    parser.add_argument("--strategy", type=str, default=DEFAULT_STRATEGY_ALIAS, help="fixed|overlap|recursive|semantic")
    parser.add_argument(
        "--mode",
        type=str,
        default=DEFAULT_RETRIEVAL_MODE,
        choices=list(VALID_RETRIEVAL_MODES),
        help="Retrieval mode.",
    )
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Final passages to return (1..20).")
    parser.add_argument("--dense-candidate-k", type=int, default=DEFAULT_DENSE_CANDIDATE_K)
    parser.add_argument("--bm25-candidate-k", type=int, default=DEFAULT_BM25_CANDIDATE_K)
    parser.add_argument("--rrf-k", type=int, default=DEFAULT_RRF_K)
    parser.add_argument("--rerank-candidate-k", type=int, default=DEFAULT_RERANK_CANDIDATE_K)
    parser.add_argument("--document-id", type=str, default=None, help="Optional document_id filter.")
    parser.add_argument("--build-bm25", action="store_true", help="Build all 4 persistent BM25 keyword indexes.")
    parser.add_argument("--interactive", action="store_true", help="Launch interactive terminal QA loop.")
    parser.add_argument("--smoke-test", action="store_true", help="Run development smoke-test suite.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output cleanly.")
    parser.add_argument("--list-strategies", action="store_true", help="List available Qdrant strategy collections.")
    parser.add_argument("--list-docs", action="store_true", help="List indexed corpus documents.")
    parser.add_argument("--llm-status", action="store_true", help="Report non-secret LLM provider & auth status.")
    parser.add_argument("--verify-gemini", action="store_true", help="Verify exact Gemini model availability when authorized.")
    parser.add_argument(
        "--llm-mode",
        type=str,
        default="auto",
        choices=["auto", "local", "gemini"],
        help="LLM selection mode: auto (authorized Gemini else local fallback), local, or gemini.",
    )
    parser.add_argument("--allow-external-llm", action="store_true", help="Explicit opt-in for external LLM API calls.")
    parser.add_argument("--allow-external-corpus", action="store_true", help="Explicit opt-in for external corpus transmission.")
    args = parser.parse_args(argv)

    try:
        if args.build_bm25:
            bm25_out = BM25StoreManager().build_all_indexes()
            print(json.dumps(bm25_out, indent=2))
            if not (args.question or args.smoke_test or args.interactive or args.llm_status or args.verify_gemini):
                return 0

        explicit_llm = None
        if args.llm_mode == "local":
            explicit_llm = LocalExtractiveLLMProvider()
        elif args.llm_mode == "gemini":
            explicit_llm = GeminiOpenAIProvider(
                allow_external_api=args.allow_external_llm,
                allow_real_corpus_transmission=args.allow_external_corpus,
            )

        with DocuMindRAGPipeline(
            llm_provider=explicit_llm,
            allow_external_api=args.allow_external_llm,
            allow_real_corpus_transmission=args.allow_external_corpus,
        ) as pipeline:
            if args.llm_status:
                print(json.dumps(pipeline.llm_resolution_status, indent=2))
                return 0
            if args.verify_gemini:
                gem = GeminiOpenAIProvider(
                    allow_external_api=args.allow_external_llm,
                    allow_real_corpus_transmission=args.allow_external_corpus,
                )
                print(json.dumps(gem.verify_model_availability(), indent=2))
                return 0
            if args.list_strategies:
                print(json.dumps(pipeline.retriever.list_strategies(), indent=2))
                return 0
            if args.list_docs:
                print(json.dumps(pipeline.retriever.list_documents(), indent=2))
                return 0
            if args.smoke_test:
                payload = run_smoke_suite(pipeline)
                if args.json:
                    print(json.dumps(payload, indent=2, ensure_ascii=False))
                else:
                    for item in payload["single_turn_results"]:
                        print("=" * 72)
                        res = item["result"]
                        print(f"CASE: {item['case_id']} | mode={res['retrieval_mode']} | strategy={res['strategy_alias']}")
                        print(f"Q: {res['question']}")
                        print(f"Status: {res['grounded_status']}")
                        print(f"A: {res['answer_text']}")
                        lat = res["latency"]
                        print(
                            f"Latency: total={lat['total_ms']}ms (ret={lat['retrieval_ms']}ms, "
                            f"dense={lat['dense_ms']}ms, bm25={lat['bm25_ms']}ms, gen={lat['generation_ms']}ms)"
                        )
                return 0
            if args.question:
                res = pipeline.ask(
                    args.question,
                    strategy=args.strategy,
                    mode=args.mode,
                    top_k=args.top_k,
                    document_id=args.document_id,
                    dense_candidate_k=args.dense_candidate_k,
                    bm25_candidate_k=args.bm25_candidate_k,
                    rrf_k=args.rrf_k,
                    rerank_candidate_k=args.rerank_candidate_k,
                )
                if args.json:
                    print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
                else:
                    print(res.format_human())
                return 0
            if args.interactive or (not args.question and not args.smoke_test and not args.build_bm25 and not args.llm_status and not args.verify_gemini):
                return run_interactive_cli(
                    pipeline,
                    initial_strategy=args.strategy,
                    initial_mode=args.mode,
                    initial_top_k=args.top_k,
                    initial_document_id=args.document_id,
                )
        return 0
    except (RetrieverError, RerankerError, LLMError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
