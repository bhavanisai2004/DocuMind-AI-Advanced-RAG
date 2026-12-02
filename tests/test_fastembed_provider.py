"""Tests for FastEmbedProvider, SQLite cache identity, no-truncation policy, and local CPU smoke run."""

from __future__ import annotations

import math
from pathlib import Path
import shutil
import tempfile
import unittest

from app.chunking.semantic_similarity import cosine_similarity
from app.embeddings.embedding_contracts import (
    EMBEDDING_PROVIDER_STATUS_CONFIGURED,
    EmbeddingConfigError,
    EmbeddingValidationError,
    embed_texts_validated,
)
from app.embeddings.fastembed_provider import (
    DEFAULT_EXPECTED_DIMENSION,
    DEFAULT_FASTEMBED_CACHE_DIR,
    DEFAULT_FASTEMBED_MODEL_ID,
    OVERSIZED_POLICY_FAIL_CLOSED,
    OVERSIZED_POLICY_WEIGHTED_WINDOW_POOL,
    PURPOSE_PASSAGE,
    PURPOSE_QUERY,
    PURPOSE_SEMANTIC_SENTENCE,
    FastEmbedProvider,
    compute_embedding_cache_key,
    get_process_memory_metrics,
)

TESTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TESTS_DIR.parent


class _FakeOnnxBackend:
    """Offline lightweight fake backend mimicking FastEmbed's yield contract."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str], int]] = []

    def passage_embed(self, texts: list[str], *, batch_size: int = 8, parallel: None = None):
        self.calls.append(("passage", list(texts), batch_size))
        for t in texts:
            v = [float(len(t) % 17 + 1), float(sum(ord(c) for c in t) % 23 + 1), 0.5, 0.25]
            norm = math.hypot(*v)
            yield [x / norm for x in v]

    def query_embed(self, texts: list[str], *, batch_size: int = 8, parallel: None = None):
        self.calls.append(("query", list(texts), batch_size))
        for t in texts:
            v = [0.25, 0.5, float(len(t) % 19 + 1), float(sum(ord(c) for c in t) % 13 + 1)]
            norm = math.hypot(*v)
            yield [x / norm for x in v]


class TestFastEmbedProvider(unittest.TestCase):
    """Focused tests for caching, purpose isolation, no silent truncation, and real ONNX smoke test."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp(prefix="_tmp_fe_prov_", dir=str(TESTS_DIR)))
        self.cache_dir = self.temp_dir / "model_cache"
        self.cache_db = self.temp_dir / "embedding_cache.sqlite3"

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _make_fake_provider(self, **kwargs) -> tuple[FastEmbedProvider, _FakeOnnxBackend]:
        fake = _FakeOnnxBackend()
        prov = FastEmbedProvider(
            cache_dir=self.cache_dir,
            cache_db_path=self.cache_db,
            workspace_root=PROJECT_ROOT,
            expected_dimension=4,
            _backend_override=fake,
            _count_tokens_fn_override=lambda s: len(s.split()) + 2,
            **kwargs,
        )
        return prov, fake

    def test_01_cache_key_isolates_purpose_model_revision_and_policy(self) -> None:
        k_p = compute_embedding_cache_key(
            provider_fingerprint="a" * 64,
            model_id="BAAI/bge-small-en-v1.5",
            model_revision="rev1",
            embedding_dimension=384,
            normalization_mode="l2_unit",
            purpose=PURPOSE_PASSAGE,
            oversized_text_policy=OVERSIZED_POLICY_FAIL_CLOSED,
            text_sha256="b" * 64,
        )
        k_q = compute_embedding_cache_key(
            provider_fingerprint="a" * 64,
            model_id="BAAI/bge-small-en-v1.5",
            model_revision="rev1",
            embedding_dimension=384,
            normalization_mode="l2_unit",
            purpose=PURPOSE_QUERY,
            oversized_text_policy=OVERSIZED_POLICY_FAIL_CLOSED,
            text_sha256="b" * 64,
        )
        k_w = compute_embedding_cache_key(
            provider_fingerprint="a" * 64,
            model_id="BAAI/bge-small-en-v1.5",
            model_revision="rev1",
            embedding_dimension=384,
            normalization_mode="l2_unit",
            purpose=PURPOSE_PASSAGE,
            oversized_text_policy=OVERSIZED_POLICY_WEIGHTED_WINDOW_POOL,
            text_sha256="b" * 64,
        )
        self.assertEqual(len({k_p, k_q, k_w}), 3)

    def test_02_fail_closed_refuses_silent_truncation_and_counts_instruction(self) -> None:
        prov, _ = self._make_fake_provider(
            query_instruction="Represent this sentence for searching relevant passages: "
        )
        oversized = "word " * 511  # 511 + 2 special tokens = 513 > 512
        try:
            with self.assertRaises(EmbeddingValidationError):
                prov.embed_passages([oversized])

            near_limit = "word " * 505  # passes raw, exceeds 512 once 8-word instruction added
            self.assertLessEqual(prov.count_tokens(near_limit, purpose=PURPOSE_PASSAGE), 512)
            self.assertGreater(prov.count_tokens(near_limit, purpose=PURPOSE_QUERY), 512)
            with self.assertRaises(EmbeddingValidationError):
                prov.embed_queries([near_limit])
        finally:
            prov.close()

    def test_03_weighted_window_pool_preserves_all_tokens_and_caches_by_purpose(self) -> None:
        prov, fake = self._make_fake_provider(
            default_purpose=PURPOSE_SEMANTIC_SENTENCE,
            oversized_text_policy=OVERSIZED_POLICY_WEIGHTED_WINDOW_POOL,
        )
        try:
            oversized = " ".join(f"tok{i}" for i in range(540))
            det = prov.embed_texts_with_details([oversized], purpose=PURPOSE_PASSAGE)
            self.assertEqual(det["window_counts"], [2])
            self.assertEqual(det["raw_token_counts"], [542])
            self.assertEqual(len(det["windowed_events"]), 1)
            self.assertEqual(det["cache_misses_in_call"], 1)
            self.assertEqual(len(fake.calls), 1)
            self.assertEqual(len(fake.calls[0][1]), 2)  # 2 windows embedded

            # Second identical passage call hits SQLite cache without calling backend
            det_hit = prov.embed_texts_with_details([oversized], purpose=PURPOSE_PASSAGE)
            self.assertEqual(det_hit["cache_hits_in_call"], 1)
            self.assertEqual(det_hit["cache_misses_in_call"], 0)
            self.assertEqual(len(fake.calls), 1)
            self.assertEqual(det_hit["response"].vectors, det["response"].vectors)

            # Query purpose never inherits passage cache and refuses window pooling
            with self.assertRaises(EmbeddingConfigError):
                prov.embed_texts_with_details(
                    ["short query"],
                    purpose=PURPOSE_QUERY,
                    oversized_text_policy=OVERSIZED_POLICY_WEIGHTED_WINDOW_POOL,
                )
        finally:
            prov.close()

    def test_04_rejects_unsafe_cache_paths(self) -> None:
        with self.assertRaises(Exception):
            FastEmbedProvider(
                cache_dir=PROJECT_ROOT / "data" / "raw",
                cache_db_path=self.cache_db,
                workspace_root=PROJECT_ROOT,
                expected_dimension=4,
                _backend_override=_FakeOnnxBackend(),
            )

    def test_05_real_fastembed_smoke_when_cached_locally(self) -> None:
        model_root = PROJECT_ROOT / DEFAULT_FASTEMBED_CACHE_DIR / "models--Qdrant--bge-small-en-v1.5-onnx-Q"
        if not model_root.exists():
            self.skipTest("FastEmbed model not downloaded yet.")

        prov = FastEmbedProvider(
            model_id=DEFAULT_FASTEMBED_MODEL_ID,
            cache_dir=DEFAULT_FASTEMBED_CACHE_DIR,
            cache_db_path=self.cache_db,
            workspace_root=PROJECT_ROOT,
            threads=1,
            batch_size=8,
            local_files_only=True,
            default_purpose=PURPOSE_PASSAGE,
        )
        try:
            self.assertEqual(prov.metadata.embedding_dimension, DEFAULT_EXPECTED_DIMENSION)
            self.assertEqual(prov.metadata.provider_status, EMBEDDING_PROVIDER_STATUS_CONFIGURED)
            self.assertFalse(prov.metadata.is_mock)
            self.assertIn("model_optimized.onnx", prov.model_artifact_manifest)

            p_resp = embed_texts_validated(
                prov,
                [
                    "Self-attention connects all positions in constant sequential operations.",
                    "Cosine similarity compares semantic orientation across dense vectors.",
                ],
            )
            q_resp = prov.embed_queries("How does self-attention connect token positions?")
            self.assertEqual(len(p_resp.vectors[0]), 384)
            self.assertEqual(len(q_resp.vectors[0]), 384)
            self.assertGreater(
                cosine_similarity(q_resp.vectors[0], p_resp.vectors[0]),
                cosine_similarity(q_resp.vectors[0], p_resp.vectors[1]),
            )

            # Verify no silent truncation on >512 real WordPiece tokens
            too_long = "attention " * 550
            self.assertGreater(prov.count_tokens(too_long, purpose=PURPOSE_PASSAGE), 512)
            with self.assertRaises(EmbeddingValidationError):
                prov.embed_passages([too_long])

            mem = get_process_memory_metrics()
            self.assertGreater(mem.get("working_set_mb", 0.0), 10.0)
        finally:
            prov.close()


if __name__ == "__main__":
    unittest.main()
