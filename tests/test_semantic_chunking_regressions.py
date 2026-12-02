"""M03-C-FIX-01 Regression and edge-case test suite (40+ scenarios across FIX-01..FIX-04)."""

from __future__ import annotations

import hashlib
import json
import math
import sys
import unittest
from pathlib import Path

from app.chunking.chunk_contracts import (
    STRATEGY_FIXED_SIZE,
    STRATEGY_FIXED_SIZE_OVERLAP,
    STRATEGY_RECURSIVE,
    generate_chunk_id,
    sha256_text,
    validate_chunk_record,
)
from app.chunking.fixed_size_chunker import (
    compute_page_interval_coverage,
    reconstruct_page_from_chunks,
)
from app.chunking.semantic_chunker import (
    SemanticConfigError,
    SemanticProviderGuardError,
    chunk_page_semantically,
    load_semantic_chunking_config,
    validate_semantic_configuration,
)
from app.chunking.semantic_similarity import (
    SemanticSimilarityError,
    cosine_similarity,
    dot_product,
    validate_vector,
    vector_magnitude,
)
from app.embeddings.embedding_contracts import (
    EMBEDDING_PROVIDER_STATUS_CONFIGURED,
    EMBEDDING_PROVIDER_STATUS_MOCK_ONLY,
    EmbeddingConfigError,
    EmbeddingProviderMetadata,
    EmbeddingValidationError,
    validate_numeric_vector,
)
from app.embeddings.mock_embedding_provider import MockEmbeddingProvider

CFG_SHA = "0" * 64


def _make_page(
    text: str,
    *,
    document_id: str = "doc_reg_fix01",
    page_number: int = 1,
    warnings: list[str] | None = None,
) -> dict:
    n = len(text)
    segs = [[0, n, 0, n, "unchanged"]] if n > 0 else []
    return {
        "preprocessing_schema_version": "1.0.0",
        "preprocessing_config_version": "1.0.0",
        "preprocessing_config_sha256": "a" * 64,
        "document_id": document_id,
        "page_id": f"{document_id}_p{page_number:04d}",
        "filename": "regression.pdf",
        "source_filename": "regression.pdf",
        "relative_path": "data/raw/regression.pdf",
        "source_relative_path": "data/raw/regression.pdf",
        "source_sha256": "b" * 64,
        "page_number": page_number,
        "page_number_basis": "1_based_physical_pdf_page_index",
        "total_document_pages": 1,
        "title": "Regression Sample",
        "title_verification_status": "INFERRED_FROM_FILENAME",
        "document_type": "research_paper",
        "publication_identifier": "arXiv:0000.00000",
        "source_url": "https://example.org/reg",
        "source_verification_status": "INFERRED_FROM_FILENAME",
        "license_status": "NOT_VERIFIED",
        "original_extraction_status": "EXTRACTED",
        "original_text_sha256": sha256_text(text),
        "cleaned_text": text,
        "cleaned_text_sha256": sha256_text(text),
        "original_character_count": n,
        "cleaned_character_count": n,
        "is_empty_or_whitespace": n > 0 and not text.strip(),
        "quality_warnings": list(warnings or []),
        "preprocessing_status": "PREPROCESSED_WITH_WARNINGS" if warnings else "PREPROCESSED",
        "span_mapping": {
            "format": "compact_half_open_codepoint_segments_v1",
            "original_length": n,
            "cleaned_length": n,
            "segment_count": len(segs),
            "segments": segs,
        },
    }


def _make_raw_cfg(
    *,
    cfg_id: str = "SEMANTIC_REG_TEST",
    max_size: int = 200,
    pref_min: int = 20,
    max_overlap: int = 20,
    overlap_policy: str = "complete_units_up_to_target",
    threshold: float = 0.65,
    provider_status: str = "MOCK_ONLY",
) -> dict:
    return {
        "schema_version": "1.0.0",
        "configuration_id": cfg_id,
        "strategy": "semantic",
        "maximum_chunk_size": max_size,
        "preferred_minimum_chunk_size": pref_min,
        "maximum_overlap": max_overlap,
        "overlap_policy": overlap_policy,
        "measurement_unit": "unicode_codepoints",
        "cross_page_chunking": False,
        "similarity_metric": "cosine_similarity",
        "initial_similarity_threshold": threshold,
        "boundary_rule": "split_when_similarity_below_threshold",
        "embedding_provider_status": provider_status,
    }


class _FixedSyntheticRealLikeProvider:
    """Test double declaring non-mock CONFIGURED metadata to isolate mock vs. real identity tests."""

    def __init__(self, *, provider_id: str, model_id: str, model_revision: str, dim: int) -> None:
        self._meta = EmbeddingProviderMetadata(
            provider_id=provider_id,
            model_id=model_id,
            model_revision=model_revision,
            embedding_dimension=dim,
            provider_status=EMBEDDING_PROVIDER_STATUS_CONFIGURED,
            is_mock=False,
            normalization_mode="unit_test_double",
        )
        self._dim = dim

    @property
    def metadata(self) -> EmbeddingProviderMetadata:
        return self._meta

    def embed_batch(self, texts: list[str] | tuple[str, ...]):
        from app.embeddings.embedding_contracts import (
            REAL_PROVIDER_CLASSIFICATION,
            EmbeddingBatchResponse,
        )

        vec = tuple([1.0] + [0.0] * (self._dim - 1))
        return EmbeddingBatchResponse(
            vectors=tuple(vec for _ in texts),
            metadata=self._meta,
            ordered_indices=tuple(range(len(texts))),
            is_mock=False,
            classification=REAL_PROVIDER_CLASSIFICATION,
        )


class TestSemanticIdentityIsolation(unittest.TestCase):
    """FIX-01 regression tests (Scenarios 1-9)."""

    def test_01_different_providers_generate_different_semantic_ids(self) -> None:
        page = _make_page("First sentence here. Second sentence here.")
        cfg = validate_semantic_configuration(_make_raw_cfg())
        p1 = MockEmbeddingProvider(vector_fn=lambda i, t: [1.0, 0.0], embedding_dimension=2, provider_id="prov_alpha")
        p2 = MockEmbeddingProvider(vector_fn=lambda i, t: [1.0, 0.0], embedding_dimension=2, provider_id="prov_beta")
        c1 = chunk_page_semantically(page, p1, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)
        c2 = chunk_page_semantically(page, p2, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)
        self.assertEqual(c1[0]["chunk_text"], c2[0]["chunk_text"])
        self.assertNotEqual(c1[0]["chunk_id"], c2[0]["chunk_id"])
        self.assertIn("semantic_execution_fingerprint", c1[0])
        self.assertNotEqual(c1[0]["semantic_execution_fingerprint"], c2[0]["semantic_execution_fingerprint"])

    def test_02_different_models_generate_different_semantic_ids(self) -> None:
        page = _make_page("First sentence here. Second sentence here.")
        cfg = validate_semantic_configuration(_make_raw_cfg())
        p1 = MockEmbeddingProvider(vector_fn=lambda i, t: [1.0, 0.0], embedding_dimension=2, model_id="model_x")
        p2 = MockEmbeddingProvider(vector_fn=lambda i, t: [1.0, 0.0], embedding_dimension=2, model_id="model_y")
        c1 = chunk_page_semantically(page, p1, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)
        c2 = chunk_page_semantically(page, p2, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)
        self.assertNotEqual(c1[0]["chunk_id"], c2[0]["chunk_id"])

    def test_03_different_revisions_generate_different_semantic_ids(self) -> None:
        page = _make_page("First sentence here. Second sentence here.")
        cfg = validate_semantic_configuration(_make_raw_cfg())
        p1 = MockEmbeddingProvider(vector_fn=lambda i, t: [1.0, 0.0], embedding_dimension=2, model_revision="rev_1")
        p2 = MockEmbeddingProvider(vector_fn=lambda i, t: [1.0, 0.0], embedding_dimension=2, model_revision="rev_2")
        c1 = chunk_page_semantically(page, p1, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)
        c2 = chunk_page_semantically(page, p2, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)
        self.assertNotEqual(c1[0]["chunk_id"], c2[0]["chunk_id"])

    def test_04_different_dimensions_generate_different_semantic_ids(self) -> None:
        page = _make_page("First sentence here. Second sentence here.")
        cfg = validate_semantic_configuration(_make_raw_cfg())
        p1 = MockEmbeddingProvider(vector_fn=lambda i, t: [1.0, 0.0], embedding_dimension=2)
        p2 = MockEmbeddingProvider(vector_fn=lambda i, t: [1.0, 0.0, 0.0], embedding_dimension=3)
        c1 = chunk_page_semantically(page, p1, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)
        c2 = chunk_page_semantically(page, p2, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)
        self.assertNotEqual(c1[0]["chunk_id"], c2[0]["chunk_id"])

    def test_05_different_overlap_policies_change_configuration_identity(self) -> None:
        # Compare valid configuration fingerprint against modified overlap policy representation
        c_a = validate_semantic_configuration(_make_raw_cfg(cfg_id="SEM_A", overlap_policy="complete_units_up_to_target"))
        from app.chunking.semantic_chunker import _compute_semantic_config_sha256

        h_other = _compute_semantic_config_sha256({**c_a, "overlap_policy": "alternate_policy_v2"})
        self.assertNotEqual(c_a["configuration_sha256"], h_other)

    def test_06_different_similarity_thresholds_change_configuration_identity(self) -> None:
        c_065 = validate_semantic_configuration(_make_raw_cfg(threshold=0.65))
        c_080 = validate_semantic_configuration(_make_raw_cfg(threshold=0.80))
        self.assertNotEqual(c_065["configuration_sha256"], c_080["configuration_sha256"])

    def test_07_identical_execution_produces_deterministic_ids(self) -> None:
        page = _make_page("First sentence here. Second sentence here. Third sentence.")
        cfg = validate_semantic_configuration(_make_raw_cfg(threshold=0.5))
        p1 = MockEmbeddingProvider(vector_fn=lambda i, t: [1.0, 0.0], embedding_dimension=2)
        p2 = MockEmbeddingProvider(vector_fn=lambda i, t: [1.0, 0.0], embedding_dimension=2)
        r1 = chunk_page_semantically(page, p1, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)
        r2 = chunk_page_semantically(page, p2, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)
        self.assertEqual([c["chunk_id"] for c in r1], [c["chunk_id"] for c in r2])

    def test_08_mock_and_real_identities_remain_separate(self) -> None:
        meta_mock = EmbeddingProviderMetadata(
            provider_id="same_prov",
            model_id="same_model",
            model_revision="1.0.0",
            embedding_dimension=2,
            provider_status=EMBEDDING_PROVIDER_STATUS_MOCK_ONLY,
            is_mock=True,
            normalization_mode="same_norm",
        )
        meta_real = EmbeddingProviderMetadata(
            provider_id="same_prov",
            model_id="same_model",
            model_revision="1.0.0",
            embedding_dimension=2,
            provider_status=EMBEDDING_PROVIDER_STATUS_CONFIGURED,
            is_mock=False,
            normalization_mode="same_norm",
        )
        self.assertNotEqual(meta_mock.compute_provider_fingerprint(), meta_real.compute_provider_fingerprint())

        page = _make_page("Only one sentence.")
        cfg_mock = validate_semantic_configuration(_make_raw_cfg(provider_status="MOCK_ONLY"))
        cfg_real = validate_semantic_configuration(_make_raw_cfg(provider_status="CONFIGURED"))
        mock_p = MockEmbeddingProvider(
            vector_fn=lambda i, t: [1.0, 0.0],
            embedding_dimension=2,
            provider_id="same_prov",
            model_id="same_model",
            model_revision="1.0.0",
        )
        real_p = _FixedSyntheticRealLikeProvider(
            provider_id="same_prov",
            model_id="same_model",
            model_revision="1.0.0",
            dim=2,
        )
        c_mock = chunk_page_semantically(page, mock_p, cfg_mock, CFG_SHA, allow_mock_for_synthetic_test=True)
        c_real = chunk_page_semantically(page, real_p, cfg_real, CFG_SHA, allow_mock_for_synthetic_test=False)
        self.assertNotEqual(c_mock[0]["chunk_id"], c_real[0]["chunk_id"])

    def test_09_existing_non_semantic_ids_remain_unchanged(self) -> None:
        # Exact M03-A / M03-B chunk_id determinism without execution_fingerprint parameter
        cid_fixed = generate_chunk_id(
            document_id="doc_1706_03762v7_ef0e5369",
            page_id="doc_1706_03762v7_ef0e5369_p0001",
            configuration_id="FIXED_1000_0_V1",
            configuration_sha256="b863316cf3f9d748520aeb4206f01746fb6e7f99dd4676af5024ab75acad38be",
            cleaned_start_offset=0,
            cleaned_end_offset=1000,
            chunk_text_sha256="a" * 64,
        )
        expected = (
            "doc_1706_03762v7_ef0e5369_p0001__fixed_1000_0_v1__000000_001000_"
            + hashlib.sha256(
                (
                    "doc_1706_03762v7_ef0e5369|doc_1706_03762v7_ef0e5369_p0001|"
                    "FIXED_1000_0_V1|b863316cf3f9d748520aeb4206f01746fb6e7f99dd4676af5024ab75acad38be|"
                    "0:1000|" + ("a" * 64)
                ).encode("utf-8")
            ).hexdigest()[:12]
        )
        self.assertEqual(cid_fixed, expected)
        self.assertNotEqual(STRATEGY_FIXED_SIZE, STRATEGY_FIXED_SIZE_OVERLAP)
        self.assertNotEqual(STRATEGY_RECURSIVE, "semantic")


class TestNumericalStability(unittest.TestCase):
    """FIX-02 regression tests (Scenarios 10-20)."""

    def test_10_subnormal_vectors_rejected_by_both_validators(self) -> None:
        subnormals = [
            [1e-320, 2e-320],
            [1e-322, 1e-322],
            [1e-320, 1e-320],
            [1e-312, 2e-312],
            [1e-315, 2e-315],
            [5e-324, 5e-324],
        ]
        for vec in subnormals:
            with self.subTest(vec=vec):
                with self.assertRaises(SemanticSimilarityError):
                    validate_vector(vec)
                with self.assertRaises(EmbeddingValidationError):
                    validate_numeric_vector(vec)
                with self.assertRaises(SemanticSimilarityError):
                    cosine_similarity(vec, vec)

    def test_11_extremely_small_supported_vectors_self_similarity_one(self) -> None:
        vec = [1e-200, 1e-200]
        self.assertAlmostEqual(cosine_similarity(vec, vec), 1.0, places=12)
        small_normal = [1e-307, 1e-307]
        self.assertAlmostEqual(cosine_similarity(small_normal, small_normal), 1.0, places=12)

    def test_12_extremely_large_supported_vectors_self_similarity_one_and_overflow_norm_rejected(self) -> None:
        big = [1e307, 1e307]
        self.assertAlmostEqual(cosine_similarity(big, big), 1.0, places=12)
        big_3d = [1e308, 1e308, 1e308]  # sqrt(3)*1e308 ≈ 1.732e308 <= sys.float_info.max
        self.assertAlmostEqual(cosine_similarity(big_3d, big_3d), 1.0, places=12)
        too_big = [1e308, 1e308, 1e308, 1e308]  # sqrt(4)*1e308 = 2e308 -> inf overflow
        with self.assertRaises(SemanticSimilarityError):
            validate_vector(too_big)
        with self.assertRaises(EmbeddingValidationError):
            validate_numeric_vector(too_big)

    def test_13_dot_product_underflow_rejected(self) -> None:
        with self.assertRaises(SemanticSimilarityError):
            dot_product([1e-200, 1e-200], [1e-200, 1e-200])

    def test_14_dot_product_overflow_rejected(self) -> None:
        with self.assertRaises(SemanticSimilarityError):
            dot_product([1e307, 1e307], [1e307, 1e307])

    def test_15_orthogonal_vectors_return_zero(self) -> None:
        a = [1.0, 0.0, 2.0, 0.0]
        b = [0.0, 3.0, 0.0, 4.0]
        self.assertEqual(dot_product(a, b), 0.0)
        self.assertEqual(cosine_similarity(a, b), 0.0)

    def test_16_legitimate_cancellation_returns_zero(self) -> None:
        a = [1.0, 1.0]
        b = [1.0, -1.0]
        self.assertEqual(dot_product(a, b), 0.0)
        self.assertEqual(cosine_similarity(a, b), 0.0)

    def test_17_opposite_vectors_return_minus_one(self) -> None:
        a = [3.0, -4.0, 5.0]
        b = [-3.0, 4.0, -5.0]
        self.assertAlmostEqual(cosine_similarity(a, b), -1.0, places=12)

    def test_18_zero_norm_rejection(self) -> None:
        with self.assertRaises(SemanticSimilarityError):
            validate_vector([0.0, 0.0, 0.0])
        with self.assertRaises(EmbeddingValidationError):
            validate_numeric_vector([0.0, 0.0, 0.0])

    def test_19_non_finite_and_int_overflow_rejection(self) -> None:
        for bad in ([float("nan"), 1.0], [float("inf"), 1.0], [float("-inf"), 1.0], [10**400, 1.0]):
            with self.subTest(bad=str(bad)[:30]):
                with self.assertRaises(SemanticSimilarityError):
                    validate_vector(bad)
                with self.assertRaises(EmbeddingValidationError):
                    validate_numeric_vector(bad)

    def test_20_embedding_validation_and_cosine_validation_agree(self) -> None:
        valid_cases = [[1.0, 2.0], [1e-200, 2e-200], [1e307, 1e307], [1e308, 1e308, 1e308], [-3.5, 4.5]]
        for v in valid_cases:
            self.assertEqual(validate_vector(v), validate_numeric_vector(v))
        invalid_cases = [[], [0.0, 0.0], [True, 1.0], [1e-320, 2e-320], [1e308, 1e308, 1e308, 1e308]]
        for v in invalid_cases:
            with self.assertRaises(SemanticSimilarityError):
                validate_vector(v)
            with self.assertRaises(EmbeddingValidationError):
                validate_numeric_vector(v)


class TestWhitespaceAndSourceCoverage(unittest.TestCase):
    """FIX-03 regression tests (Scenarios 21-30)."""

    def test_21_leading_whitespace_zero_overlap(self) -> None:
        text = "   \n\nSecond sentence here with content."
        page = _make_page(text)
        cfg = validate_semantic_configuration(_make_raw_cfg(max_size=100, pref_min=3, max_overlap=0, threshold=0.9))
        provider = MockEmbeddingProvider(vector_fn=lambda i, t: [1.0, 0.0] if i == 0 else [0.0, 1.0], embedding_dimension=2)
        chunks = chunk_page_semantically(page, provider, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)
        self.assertGreaterEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["cleaned_start_offset"], 0)
        self.assertEqual(chunks[-1]["cleaned_end_offset"], len(text))
        self.assertEqual(chunks[0]["actual_overlap_with_previous"], 0)
        cov = compute_page_interval_coverage([(c["cleaned_start_offset"], c["cleaned_end_offset"]) for c in chunks], len(text))
        self.assertEqual(cov["uncovered_characters"], 0)
        self.assertEqual(reconstruct_page_from_chunks(chunks, text), [])

    def test_22_leading_whitespace_positive_overlap(self) -> None:
        text = "   \n\nSecond sentence here with content."
        for max_ov in (10, 200):
            max_sz = max(250, max_ov + 50)
            cfg = validate_semantic_configuration(_make_raw_cfg(max_size=max_sz, pref_min=3, max_overlap=max_ov, threshold=0.9))
            provider = MockEmbeddingProvider(vector_fn=lambda i, t: [1.0, 0.0], embedding_dimension=2)
            chunks = chunk_page_semantically(_make_page(text), provider, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)
            self.assertEqual(chunks[0]["cleaned_start_offset"], 0)
            self.assertEqual(chunks[-1]["cleaned_end_offset"], len(text))
            self.assertEqual(chunks[0]["actual_overlap_with_previous"], 0)
            self.assertFalse(chunks[0]["semantic_boundary_reason"].startswith("semantic_boundary_detected"))
            self.assertEqual(reconstruct_page_from_chunks(chunks, text), [])

    def test_23_multiple_leading_blank_paragraphs(self) -> None:
        text = "\n\n\t\n\n  \n\nContent starts after blanks. Another content sentence."
        page = _make_page(text)
        cfg = validate_semantic_configuration(_make_raw_cfg(max_size=120, pref_min=5, max_overlap=20, threshold=0.9))
        provider = MockEmbeddingProvider(vector_fn=lambda i, t: [1.0, 0.0] if i == 0 else [0.0, 1.0], embedding_dimension=2)
        chunks = chunk_page_semantically(page, provider, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)
        self.assertEqual(chunks[0]["cleaned_start_offset"], 0)
        self.assertEqual(chunks[-1]["cleaned_end_offset"], len(text))
        self.assertEqual(reconstruct_page_from_chunks(chunks, text), [])

    def test_24_trailing_whitespace_and_tabs_unicode(self) -> None:
        text = "First sentence here.\u00a0Second here.\n\n\t \n\n"
        page = _make_page(text)
        cfg = validate_semantic_configuration(_make_raw_cfg(max_size=100, pref_min=5, max_overlap=0, threshold=0.9))
        provider = MockEmbeddingProvider(vector_fn=lambda i, t: [1.0, 0.0] if i == 0 else [0.0, 1.0], embedding_dimension=2)
        chunks = chunk_page_semantically(page, provider, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)
        self.assertEqual(chunks[0]["cleaned_start_offset"], 0)
        self.assertEqual(chunks[-1]["cleaned_end_offset"], len(text))
        self.assertEqual(reconstruct_page_from_chunks(chunks, text), [])

    def test_25_long_whitespace_interval_exceeding_max_size_preserved_without_embedding(self) -> None:
        text = (" " * 140) + "Content sentence follows after long whitespace. Second sentence here."
        seen_inputs: list[str] = []

        def _spy_vec(idx: int, s: str):
            seen_inputs.append(s)
            return [1.0, 0.0] if idx == 0 else [0.0, 1.0]

        cfg = validate_semantic_configuration(_make_raw_cfg(max_size=60, pref_min=10, max_overlap=10, threshold=0.9))
        provider = MockEmbeddingProvider(vector_fn=_spy_vec, embedding_dimension=2)
        chunks = chunk_page_semantically(_make_page(text), provider, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)
        self.assertTrue(all(s.strip() != "" for s in seen_inputs), f"Whitespace-only unit sent to provider: {seen_inputs!r}")
        self.assertEqual(chunks[0]["cleaned_start_offset"], 0)
        self.assertEqual(chunks[-1]["cleaned_end_offset"], len(text))
        for c in chunks:
            self.assertLessEqual(c["character_count"], 60)
        self.assertEqual(reconstruct_page_from_chunks(chunks, text), [])

    def test_26_whitespace_only_page_preserved_without_calling_provider(self) -> None:
        ws = "   \n\t \n\n  "
        page = _make_page(ws)
        called = False

        def _fail_if_called(idx: int, s: str):
            nonlocal called
            called = True
            return [1.0, 0.0]

        cfg = validate_semantic_configuration(_make_raw_cfg(max_size=100, pref_min=5, max_overlap=0))
        provider = MockEmbeddingProvider(vector_fn=_fail_if_called, embedding_dimension=2)
        chunks = chunk_page_semantically(page, provider, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)
        self.assertFalse(called)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["chunk_text"], ws)
        self.assertTrue(chunks[0]["is_empty_or_whitespace"])
        self.assertEqual(chunks[0]["cleaned_start_offset"], 0)
        self.assertEqual(chunks[0]["cleaned_end_offset"], len(ws))
        self.assertEqual(validate_chunk_record(chunks[0], expected_config=cfg, page_record=page), [])

    def test_27_exact_source_coverage_verified(self) -> None:
        text = "  \n\nAlpha.  \n\n  \n\nBeta follows here.   "
        page = _make_page(text)
        cfg = validate_semantic_configuration(_make_raw_cfg(max_size=80, pref_min=5, max_overlap=10, threshold=0.8))
        provider = MockEmbeddingProvider(vector_fn=lambda i, t: [1.0, 0.0] if i % 2 == 0 else [0.0, 1.0], embedding_dimension=2)
        chunks = chunk_page_semantically(page, provider, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)
        cov = compute_page_interval_coverage([(c["cleaned_start_offset"], c["cleaned_end_offset"]) for c in chunks], len(text))
        self.assertEqual(cov["unique_covered_characters"], len(text))
        self.assertEqual(cov["uncovered_characters"], 0)

    def test_28_first_emitted_chunk_has_zero_previous_overlap(self) -> None:
        text = "   \n\nTopic A sentence one. Topic B sentence two."
        cfg = validate_semantic_configuration(_make_raw_cfg(max_size=100, pref_min=5, max_overlap=25, threshold=0.9))
        provider = MockEmbeddingProvider(vector_fn=lambda i, t: [1.0, 0.0] if i == 0 else [0.0, 1.0], embedding_dimension=2)
        chunks = chunk_page_semantically(_make_page(text), provider, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)
        self.assertEqual(chunks[0]["actual_overlap_with_previous"], 0)

    def test_29_contiguous_emitted_chunk_indices(self) -> None:
        text = "\n\nFirst block here. Second block separated cleanly. Third block here."
        cfg = validate_semantic_configuration(_make_raw_cfg(max_size=80, pref_min=5, max_overlap=10, threshold=0.9))
        provider = MockEmbeddingProvider(vector_fn=lambda i, t: [1.0, 0.0] if i % 2 == 0 else [0.0, 1.0], embedding_dimension=2)
        chunks = chunk_page_semantically(_make_page(text), provider, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)
        self.assertEqual([c["chunk_index_within_page"] for c in chunks], list(range(len(chunks))))
        self.assertTrue(all(c["total_chunks_in_page"] == len(chunks) for c in chunks))

    def test_30_original_evidence_mapping_and_warnings_preserved(self) -> None:
        text = "   \n\nSentence with warning."
        page = _make_page(text, warnings=["Control char preserved."])
        cfg = validate_semantic_configuration(_make_raw_cfg(max_size=100, pref_min=3, max_overlap=0))
        provider = MockEmbeddingProvider(vector_fn=lambda i, t: [1.0, 0.0], embedding_dimension=2)
        chunks = chunk_page_semantically(page, provider, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["original_start_offset"], 0)
        self.assertEqual(chunks[0]["original_end_offset"], len(text))
        self.assertEqual(chunks[0]["quality_warnings"], ["Control char preserved."])
        self.assertEqual(validate_chunk_record(chunks[0], expected_config=cfg, page_record=page), [])


class TestContractHardening(unittest.TestCase):
    """FIX-04 regression tests (Scenarios 31-40)."""

    def test_31_unsafe_configuration_id_rejected(self) -> None:
        for bad_id in ("../bad id", "", "bad/id", "has space", ".hidden"):
            with self.subTest(bad_id=bad_id):
                with self.assertRaises(SemanticConfigError):
                    validate_semantic_configuration(_make_raw_cfg(cfg_id=bad_id))

    def test_32_invalid_overlap_policy_rejected(self) -> None:
        with self.assertRaises(SemanticConfigError):
            validate_semantic_configuration(_make_raw_cfg(overlap_policy="partial_arbitrary"))

    def test_33_oversized_chunk_rejected_by_validate_chunk_record(self) -> None:
        page = _make_page("One valid sentence.")
        cfg = validate_semantic_configuration(_make_raw_cfg(max_size=100, pref_min=5, max_overlap=0))
        provider = MockEmbeddingProvider(vector_fn=lambda i, t: [1.0, 0.0], embedding_dimension=2)
        rec = chunk_page_semantically(page, provider, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)[0]
        tampered = dict(rec)
        tampered["chunk_size"] = 5  # character_count (19) > chunk_size (5)
        errors = validate_chunk_record(tampered)
        self.assertTrue(any("exceed" in e.lower() or "maximum" in e.lower() or "chunk_size" in e.lower() for e in errors), errors)

    def test_34_missing_provider_metadata_rejected_on_semantic_record(self) -> None:
        page = _make_page("One sentence. Two sentences.")
        cfg = validate_semantic_configuration(_make_raw_cfg())
        provider = MockEmbeddingProvider(vector_fn=lambda i, t: [1.0, 0.0], embedding_dimension=2)
        rec = chunk_page_semantically(page, provider, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)[0]
        tampered = dict(rec)
        del tampered["embedding_provider_id"]
        errors = validate_chunk_record(tampered)
        self.assertTrue(len(errors) > 0, "Expected error when embedding_provider_id is removed.")

    def test_35_invalid_provider_or_execution_fingerprint_rejected(self) -> None:
        page = _make_page("One sentence. Two sentences.")
        cfg = validate_semantic_configuration(_make_raw_cfg())
        provider = MockEmbeddingProvider(vector_fn=lambda i, t: [1.0, 0.0], embedding_dimension=2)
        rec = chunk_page_semantically(page, provider, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)[0]
        tampered = dict(rec)
        tampered["embedding_provider_fingerprint"] = "not-a-sha256"
        errors = validate_chunk_record(tampered)
        self.assertTrue(len(errors) > 0, "Expected error for invalid provider fingerprint.")

    def test_36_inconsistent_mock_status_rejected(self) -> None:
        page = _make_page("One sentence. Two sentences.")
        cfg = validate_semantic_configuration(_make_raw_cfg())
        provider = MockEmbeddingProvider(vector_fn=lambda i, t: [1.0, 0.0], embedding_dimension=2)
        rec = chunk_page_semantically(page, provider, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)[0]
        tampered = dict(rec)
        tampered["embedding_provider_status"] = EMBEDDING_PROVIDER_STATUS_CONFIGURED  # contradicts is_mock_embedding=True
        errors = validate_chunk_record(tampered)
        self.assertTrue(len(errors) > 0, "Expected error when is_mock_embedding disagrees with embedding_provider_status.")

    def test_37_invalid_similarity_threshold_and_valid_negative_threshold(self) -> None:
        # Negative similarity thresholds in [-1, 1] are valid cosine bounds
        cfg_neg = validate_semantic_configuration(_make_raw_cfg(threshold=-0.25))
        self.assertEqual(cfg_neg["initial_similarity_threshold"], -0.25)
        for bad_t in (-1.01, 1.01, float("nan"), float("inf"), True):
            with self.subTest(bad_t=bad_t):
                with self.assertRaises(SemanticConfigError):
                    validate_semantic_configuration(_make_raw_cfg(threshold=bad_t))  # type: ignore[arg-type]

    def test_38_invalid_first_chunk_overlap_rejected(self) -> None:
        page = _make_page("One sentence. Two sentences.")
        cfg = validate_semantic_configuration(_make_raw_cfg())
        provider = MockEmbeddingProvider(vector_fn=lambda i, t: [1.0, 0.0], embedding_dimension=2)
        rec = chunk_page_semantically(page, provider, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)[0]
        tampered = dict(rec)
        tampered["chunk_index_within_page"] = 0
        tampered["actual_overlap_with_previous"] = 5
        errors = validate_chunk_record(tampered)
        self.assertTrue(len(errors) > 0, "First chunk (index 0) must reject non-zero actual_overlap_with_previous.")

    def test_39_incorrect_chunk_character_count_and_secret_provider_config_rejected(self) -> None:
        page = _make_page("One sentence.")
        cfg = validate_semantic_configuration(_make_raw_cfg())
        provider = MockEmbeddingProvider(vector_fn=lambda i, t: [1.0, 0.0], embedding_dimension=2)
        rec = chunk_page_semantically(page, provider, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)[0]
        tampered = dict(rec)
        tampered["character_count"] = 999
        errors = validate_chunk_record(tampered)
        self.assertTrue(len(errors) > 0)

        with self.assertRaises(EmbeddingConfigError):
            EmbeddingProviderMetadata(
                provider_id="p",
                model_id="m",
                model_revision="1.0",
                embedding_dimension=2,
                provider_status=EMBEDDING_PROVIDER_STATUS_CONFIGURED,
                is_mock=False,
                provider_config={"api_key": "sk-secret-value"},
            )

    def test_40_real_corpus_mock_execution_remains_blocked(self) -> None:
        cfg_v2, cfg_v2_sha = load_semantic_chunking_config()
        self.assertEqual(cfg_v2["embedding_provider_status"], "NOT_CONFIGURED")
        provider = MockEmbeddingProvider(vector_fn=lambda i, t: [1.0, 0.0], embedding_dimension=2)
        with self.assertRaises(SemanticProviderGuardError):
            chunk_page_semantically(_make_page("Corpus text."), provider, cfg_v2, cfg_v2_sha, allow_mock_for_synthetic_test=False)

        # Before M04/Phase 2 execution no semantic chunks existed; once authorized,
        # any realized semantic artifact directory must be backed by a real non-mock provider.
        for sem_dir in Path("data/processed/chunks").glob("semantic*"):
            manifest_path = sem_dir / "chunking_manifest.json"
            self.assertTrue(manifest_path.is_file(), f"Missing manifest in {sem_dir}")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            pmeta = manifest.get("provider_metadata", {})
            self.assertFalse(pmeta.get("is_mock", True))
            self.assertEqual(pmeta.get("provider_status"), EMBEDDING_PROVIDER_STATUS_CONFIGURED)
            self.assertEqual(pmeta.get("classification"), "CONFIGURED_PROVIDER")
            self.assertNotIn("mock", str(pmeta.get("provider_id", "")).lower())


if __name__ == "__main__":
    unittest.main()
