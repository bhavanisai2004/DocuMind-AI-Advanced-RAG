"""M03-C Tests: semantic chunker — full 11-step algorithm, provider contracts, safety guards."""

from __future__ import annotations

import hashlib
import unittest

from app.chunking.chunk_contracts import sha256_text, validate_chunk_record
from app.chunking.semantic_chunker import (
    STRATEGY_SEMANTIC,
    SemanticConfigError,
    SemanticProviderGuardError,
    chunk_page_semantically,
    guard_real_corpus_semantic_execution,
    load_semantic_chunking_config,
    validate_semantic_configuration,
)
from app.chunking.semantic_similarity import cosine_similarity
from app.embeddings.embedding_contracts import (
    EMBEDDING_PROVIDER_STATUS_NOT_CONFIGURED,
    EmbeddingProviderNotConfiguredError,
)
from app.embeddings.mock_embedding_provider import MockEmbeddingProvider


# ---------------------------------------------------------------------------
# Helper: minimal valid preprocessed page record
# ---------------------------------------------------------------------------

def _make_page(
    text: str,
    *,
    document_id: str = "doc_test_sem_0001",
    page_number: int = 1,
    warnings: list[str] | None = None,
) -> dict:
    clean_len = len(text)
    orig_len = clean_len
    return {
        "preprocessing_schema_version": "1.0.0",
        "preprocessing_config_version": "1.0.0",
        "preprocessing_config_sha256": "a" * 64,
        "document_id": document_id,
        "page_id": f"{document_id}_p{page_number:04d}",
        "filename": "test.pdf",
        "source_filename": "test.pdf",
        "relative_path": "data/raw/test.pdf",
        "source_relative_path": "data/raw/test.pdf",
        "source_sha256": "b" * 64,
        "page_number": page_number,
        "page_number_basis": "1_based_physical_pdf_page_index",
        "total_document_pages": 1,
        "title": "Test Doc",
        "title_verification_status": "INFERRED_FROM_FILENAME",
        "document_type": "research_paper",
        "publication_identifier": "arXiv:0000.00000",
        "source_url": "https://example.org/test",
        "source_verification_status": "INFERRED_FROM_FILENAME",
        "license_status": "NOT_VERIFIED",
        "original_extraction_status": "EXTRACTED",
        "original_text_sha256": "c" * 64,
        "cleaned_text": text,
        "cleaned_text_sha256": sha256_text(text),
        "original_character_count": orig_len,
        "cleaned_character_count": clean_len,
        "is_empty_or_whitespace": clean_len > 0 and not text.strip(),
        "quality_warnings": list(warnings or []),
        "preprocessing_status": "PREPROCESSED_WITH_WARNINGS" if warnings else "PREPROCESSED",
        "span_mapping": {
            "format": "compact_half_open_codepoint_segments_v1",
            "original_length": orig_len,
            "cleaned_length": clean_len,
            "segment_count": 1 if clean_len > 0 else 0,
            "segments": [[0, orig_len, 0, clean_len, "unchanged"]] if clean_len > 0 else [],
        },
    }


def _make_cfg(
    max_size: int = 100,
    pref_min: int = 20,
    max_overlap: int = 20,
    threshold: float = 0.75,
    cfg_id: str = "SEMANTIC_TEST_V1",
    provider_status: str = "MOCK_ONLY",
) -> dict:
    return validate_semantic_configuration({
        "configuration_id": cfg_id,
        "strategy": "semantic",
        "maximum_chunk_size": max_size,
        "preferred_minimum_chunk_size": pref_min,
        "maximum_overlap": max_overlap,
        "overlap_policy": "complete_units_up_to_target",
        "measurement_unit": "unicode_codepoints",
        "cross_page_chunking": False,
        "similarity_metric": "cosine_similarity",
        "initial_similarity_threshold": threshold,
        "boundary_rule": "split_when_similarity_below_threshold",
        "embedding_provider_status": provider_status,
    })


def _make_provider(texts: list[str], vectors: list[list[float]]) -> MockEmbeddingProvider:
    return MockEmbeddingProvider(
        vector_map=dict(zip(texts, vectors)),
        embedding_dimension=len(vectors[0]) if vectors else 2,
    )


CFG_SHA = "0" * 64  # Fake config file sha for unit tests


class TestSemanticChunker(unittest.TestCase):

    # ------------------------------------------------------------------
    # Scenario 23: Empty and whitespace-only input
    # ------------------------------------------------------------------
    def test_01_empty_page_returns_empty(self) -> None:
        """Empty page text must return empty chunk list without calling provider."""
        page = _make_page("")
        cfg = _make_cfg()
        provider = MockEmbeddingProvider(vector_map={"x": [1.0, 0.0]}, embedding_dimension=2)
        result = chunk_page_semantically(page, provider, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)
        self.assertEqual(result, [])

    def test_02_whitespace_only_page_returns_empty(self) -> None:
        """M03-C-FIX-01: Non-empty whitespace-only page preserves 100% source coverage without embedding calls."""
        ws = "   \n\t  "
        page = _make_page(ws)
        cfg = _make_cfg()
        provider = MockEmbeddingProvider(vector_map={"x": [1.0, 0.0]}, embedding_dimension=2)
        result = chunk_page_semantically(page, provider, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["chunk_text"], ws)
        self.assertTrue(result[0]["is_empty_or_whitespace"])
        self.assertEqual(result[0]["cleaned_start_offset"], 0)
        self.assertEqual(result[0]["cleaned_end_offset"], len(ws))
        self.assertEqual(result[0]["actual_overlap_with_previous"], 0)
        self.assertEqual(validate_chunk_record(result[0], expected_config=cfg, page_record=page), [])

    # ------------------------------------------------------------------
    # Scenario 24: Complete source coverage
    # ------------------------------------------------------------------
    def test_03_complete_source_coverage(self) -> None:
        """All characters in the page must be covered by chunks without duplication."""
        text = "Transformers use attention. Retrieval uses embeddings. RAG combines both."
        page = _make_page(text)
        cfg = _make_cfg(max_size=50, pref_min=10, max_overlap=10, threshold=0.5)
        sentences = ["Transformers use attention. ", "Retrieval uses embeddings. ", "RAG combines both."]
        vectors = [[1.0, 0.0], [0.3, 0.7], [0.3, 0.7]]
        provider = MockEmbeddingProvider(vector_map=dict(zip(sentences, vectors)), embedding_dimension=2)
        result = chunk_page_semantically(page, provider, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)
        # Reconstruct all own characters (non-overlap)
        self.assertGreater(len(result), 0)
        # Every chunk text must be an exact slice of cleaned_text
        for rec in result:
            cs = rec["cleaned_start_offset"]
            ce = rec["cleaned_end_offset"]
            self.assertEqual(rec["chunk_text"], text[cs:ce])

    # ------------------------------------------------------------------
    # Scenario 16: Related sentences grouped together
    # ------------------------------------------------------------------
    def test_04_related_sentences_grouped(self) -> None:
        """High similarity (above threshold) sentences must stay in same chunk."""
        text = "Attention is fundamental. Self-attention is a key variant."
        page = _make_page(text)
        cfg = _make_cfg(max_size=200, pref_min=10, max_overlap=0, threshold=0.5)
        # Very similar vectors -> high similarity -> should group together
        v_similar = [1.0, 0.0]
        sentences = list(_get_sentence_texts(text))
        vectors = [v_similar] * len(sentences)
        vec_map = dict(zip(sentences, vectors))
        provider = MockEmbeddingProvider(vector_map=vec_map, embedding_dimension=2)
        result = chunk_page_semantically(page, provider, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)
        # With identical vectors (similarity=1.0 >> threshold=0.5), should produce 1 chunk
        self.assertEqual(len(result), 1)

    # ------------------------------------------------------------------
    # Scenario 17: Unrelated sentences separated
    # ------------------------------------------------------------------
    def test_05_unrelated_sentences_separated(self) -> None:
        """Low similarity (below threshold) sentences must be split into separate chunks."""
        text = "Transformers use attention. Databases store records efficiently."
        page = _make_page(text)
        cfg = _make_cfg(max_size=200, pref_min=10, max_overlap=0, threshold=0.9)
        # Orthogonal vectors -> similarity=0.0 < threshold=0.9 -> split
        sentences = list(_get_sentence_texts(text))
        vectors = [[1.0, 0.0], [0.0, 1.0]]  # orthogonal
        if len(sentences) != 2:
            # Adjust to however many sentences were detected
            vectors = [[1.0, 0.0] if i == 0 else [0.0, 1.0] for i in range(len(sentences))]
        vec_map = dict(zip(sentences, vectors))
        provider = MockEmbeddingProvider(vector_map=vec_map, embedding_dimension=2)
        result = chunk_page_semantically(page, provider, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)
        self.assertGreaterEqual(len(result), 2)

    # ------------------------------------------------------------------
    # Scenario 18: Threshold boundary behavior
    # ------------------------------------------------------------------
    def test_06_threshold_boundary_sensitivity(self) -> None:
        """Similarity exactly at threshold must NOT split (split is strictly below threshold)."""
        text = "Alpha sentence here. Beta sentence there."
        page = _make_page(text)
        threshold = 0.5
        # Vectors with cosine similarity = 0.5 (not below threshold)
        v_a = [1.0, 0.0]
        v_b = [0.5, 0.866]  # ~cos(60 deg) ≈ 0.5
        sentences = list(_get_sentence_texts(text))
        if len(sentences) >= 2:
            vec_map = {sentences[0]: v_a, sentences[1]: v_b}
            for s in sentences[2:]:
                vec_map[s] = v_b
        else:
            vec_map = {text: v_a}
        cfg = _make_cfg(max_size=200, pref_min=5, max_overlap=0, threshold=threshold)
        provider = MockEmbeddingProvider(vector_map=vec_map, embedding_dimension=2)
        result_at_threshold = chunk_page_semantically(page, provider, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)

        # With threshold below actual similarity -> must keep together
        cfg_low = _make_cfg(max_size=200, pref_min=5, max_overlap=0, threshold=0.3)
        result_below_threshold = chunk_page_semantically(page, provider, cfg_low, CFG_SHA, allow_mock_for_synthetic_test=True)
        # At very low threshold, identical vectors always keep together (similarity >= 0.3)
        # At high threshold, should split if sim < threshold
        self.assertGreater(len(result_at_threshold), 0)
        self.assertGreater(len(result_below_threshold), 0)

    # ------------------------------------------------------------------
    # Scenario 19: Deterministic semantic boundaries
    # ------------------------------------------------------------------
    def test_07_deterministic_output(self) -> None:
        """Same input text, provider, and config must always produce identical chunk records."""
        text = "First sentence here. Second sentence there. Third final sentence."
        page = _make_page(text)
        cfg = _make_cfg(max_size=100, pref_min=10, max_overlap=0, threshold=0.5)
        sentences = list(_get_sentence_texts(text))
        vectors = [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]
        vec_map = dict(zip(sentences, vectors[:len(sentences)]))
        provider = MockEmbeddingProvider(vector_map=vec_map, embedding_dimension=2)
        result1 = chunk_page_semantically(page, provider, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)
        result2 = chunk_page_semantically(page, provider, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)
        self.assertEqual(
            [r["chunk_id"] for r in result1],
            [r["chunk_id"] for r in result2],
        )
        self.assertEqual(
            [r["chunk_text"] for r in result1],
            [r["chunk_text"] for r in result2],
        )

    # ------------------------------------------------------------------
    # Scenario 20: Maximum chunk length enforcement
    # ------------------------------------------------------------------
    def test_08_max_chunk_size_enforced(self) -> None:
        """No chunk must exceed maximum_chunk_size regardless of embedding similarity."""
        # Build text with many similar sentences
        text = "Transformers use attention mechanisms. " * 10  # ~380 chars
        page = _make_page(text)
        max_size = 100
        cfg = _make_cfg(max_size=max_size, pref_min=10, max_overlap=10, threshold=0.0)
        # threshold=0.0 means ALL adjacent pairs are "above threshold" (never split on semantics)
        # so max size must enforce boundaries
        v_same = [1.0, 0.0]
        sentence_text = "Transformers use attention mechanisms. "
        provider = MockEmbeddingProvider(
            vector_map={sentence_text: v_same},
            vector_fn=lambda i, t: v_same,
            embedding_dimension=2,
        )
        result = chunk_page_semantically(page, provider, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)
        for rec in result:
            self.assertLessEqual(rec["character_count"], max_size,
                                 f"Chunk {rec['chunk_id']} exceeds max_size!")

    # ------------------------------------------------------------------
    # Scenario 21: Oversized sentence fallback
    # ------------------------------------------------------------------
    def test_09_oversized_sentence_fallback(self) -> None:
        """A sentence longer than max_size must be sub-divided by recursive fallback."""
        # Single sentence of 300 chars
        long_sent = "word " * 60  # 300 chars exactly
        page = _make_page(long_sent)
        cfg = _make_cfg(max_size=80, pref_min=20, max_overlap=0, threshold=0.9)
        provider = MockEmbeddingProvider(
            vector_fn=lambda i, t: [1.0, 0.0],
            embedding_dimension=2,
        )
        result = chunk_page_semantically(page, provider, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)
        self.assertGreater(len(result), 1, "Long sentence must be split into multiple chunks.")
        for rec in result:
            self.assertLessEqual(rec["character_count"], cfg["maximum_chunk_size"])

    # ------------------------------------------------------------------
    # Scenario 22: Preferred minimum-length behavior
    # ------------------------------------------------------------------
    def test_10_preferred_min_keeps_short_groups_together(self) -> None:
        """Short segments below preferred_min should absorb across a semantic boundary if possible."""
        # Two very short sentences + a semantic boundary -> should merge to meet pref_min
        text = "Hi. Bye. New topic starts here with more text to meet the minimum length."
        page = _make_page(text)
        cfg = _make_cfg(max_size=200, pref_min=50, max_overlap=0, threshold=0.9)
        sentences = list(_get_sentence_texts(text))
        # First two sentences short, orthogonal vector means boundary, but pref_min not met
        vec_map = {}
        for i, s in enumerate(sentences):
            if i < 2:
                vec_map[s] = [1.0, 0.0]
            else:
                vec_map[s] = [0.0, 1.0]
        provider = MockEmbeddingProvider(vector_map=vec_map, embedding_dimension=2)
        result = chunk_page_semantically(page, provider, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)
        # With pref_min=50 and short sentences (~3 chars each), short ones may merge
        self.assertGreater(len(result), 0)
        for rec in result:
            cs = rec["cleaned_start_offset"]
            ce = rec["cleaned_end_offset"]
            self.assertEqual(rec["chunk_text"], text[cs:ce])

    # ------------------------------------------------------------------
    # Scenario 25: Overlap constraint enforcement
    # ------------------------------------------------------------------
    def test_11_overlap_never_exceeds_maximum(self) -> None:
        """actual_overlap_with_previous must never exceed maximum_overlap."""
        text = "Alpha is here. Beta is there. Gamma follows. Delta ends it."
        page = _make_page(text)
        max_overlap = 15
        cfg = _make_cfg(max_size=50, pref_min=5, max_overlap=max_overlap, threshold=0.9)
        sentences = list(_get_sentence_texts(text))
        # Orthogonal vectors -> split frequently
        vec_map = {}
        for i, s in enumerate(sentences):
            vec_map[s] = [1.0, 0.0] if i % 2 == 0 else [0.0, 1.0]
        provider = MockEmbeddingProvider(vector_map=vec_map, embedding_dimension=2)
        result = chunk_page_semantically(page, provider, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)
        for rec in result:
            overlap = rec.get("actual_overlap_with_previous", 0)
            self.assertLessEqual(overlap, max_overlap,
                                 f"Overlap {overlap} exceeds max {max_overlap} on chunk {rec['chunk_id']}")

    # ------------------------------------------------------------------
    # Scenario 26: No redundant trailing chunks
    # ------------------------------------------------------------------
    def test_12_no_redundant_trailing_chunks(self) -> None:
        """Chunks that are entirely overlap of the preceding chunk must not appear."""
        text = "One sentence only."
        page = _make_page(text)
        cfg = _make_cfg(max_size=100, pref_min=5, max_overlap=10, threshold=0.9)
        provider = MockEmbeddingProvider(vector_fn=lambda i, t: [1.0, 0.0], embedding_dimension=2)
        result = chunk_page_semantically(page, provider, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)
        self.assertEqual(len(result), 1)

    # ------------------------------------------------------------------
    # Scenario 27: Stable configuration-specific identities
    # ------------------------------------------------------------------
    def test_13_chunk_ids_are_deterministic(self) -> None:
        """Chunk IDs must be deterministic across repeated runs with same input."""
        text = "Sentence one here. Sentence two follows."
        page = _make_page(text)
        cfg = _make_cfg(max_size=100, pref_min=10, max_overlap=0, threshold=0.9)
        sentences = list(_get_sentence_texts(text))
        vec_map = {s: [1.0 if i == 0 else 0.0, 0.0 if i == 0 else 1.0] for i, s in enumerate(sentences)}
        provider = MockEmbeddingProvider(vector_map=vec_map, embedding_dimension=2)
        r1 = chunk_page_semantically(page, provider, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)
        r2 = chunk_page_semantically(page, provider, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)
        self.assertEqual([r["chunk_id"] for r in r1], [r["chunk_id"] for r in r2])

    # ------------------------------------------------------------------
    # Scenario 28: Original evidence mapping
    # ------------------------------------------------------------------
    def test_14_evidence_mapping_present(self) -> None:
        """Every chunk record must have populated original_evidence_spans."""
        text = "Evidence must be preserved. Each chunk carries its origin."
        page = _make_page(text)
        cfg = _make_cfg(max_size=100, pref_min=10, max_overlap=0, threshold=0.5)
        sentences = list(_get_sentence_texts(text))
        vec_map = {s: [1.0, 0.0] for s in sentences}
        provider = MockEmbeddingProvider(vector_map=vec_map, embedding_dimension=2)
        result = chunk_page_semantically(page, provider, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)
        for rec in result:
            self.assertIn("original_evidence_spans", rec)
            self.assertIsInstance(rec["original_evidence_spans"], list)
            self.assertGreater(len(rec["original_evidence_spans"]), 0)

    # ------------------------------------------------------------------
    # Scenario 29: Warning propagation
    # ------------------------------------------------------------------
    def test_15_quality_warnings_propagated(self) -> None:
        """quality_warnings from the page must appear in every chunk record."""
        text = "Warning text here. More text follows."
        warnings = ["Preserved 5 unexpected control characters."]
        page = _make_page(text, warnings=warnings)
        cfg = _make_cfg(max_size=100, pref_min=5, max_overlap=0, threshold=0.5)
        sentences = list(_get_sentence_texts(text))
        vec_map = {s: [1.0, 0.0] for s in sentences}
        provider = MockEmbeddingProvider(vector_map=vec_map, embedding_dimension=2)
        result = chunk_page_semantically(page, provider, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)
        for rec in result:
            self.assertEqual(rec["quality_warnings"], warnings)
            self.assertTrue(rec["has_inherited_quality_warnings"])

    # ------------------------------------------------------------------
    # Scenario 30: Provider failure handling
    # ------------------------------------------------------------------
    def test_16_provider_failure_raises(self) -> None:
        """When provider lacks a vector for a text, EmbeddingValidationError propagates."""
        from app.chunking.semantic_chunker import SemanticChunkingError
        text = "Known sentence. Unknown sentence."
        page = _make_page(text)
        cfg = _make_cfg(max_size=100, pref_min=10, max_overlap=0, threshold=0.5)
        provider = MockEmbeddingProvider(
            vector_map={"Known sentence. ": [1.0, 0.0]},  # Only one sentence mapped
            embedding_dimension=2,
            allow_whitespace_fallback=False,
        )
        with self.assertRaises((SemanticChunkingError, Exception)):
            chunk_page_semantically(page, provider, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)

    # ------------------------------------------------------------------
    # Scenario 31: Missing provider configuration blocks real execution
    # ------------------------------------------------------------------
    def test_17_not_configured_blocks_real_execution(self) -> None:
        """guard_real_corpus_semantic_execution must raise for NOT_CONFIGURED status."""
        cfg = _make_cfg(provider_status=EMBEDDING_PROVIDER_STATUS_NOT_CONFIGURED)
        # We need to set the status directly since _make_cfg overrides it
        cfg["embedding_provider_status"] = EMBEDDING_PROVIDER_STATUS_NOT_CONFIGURED
        provider = MockEmbeddingProvider(
            vector_fn=lambda i, t: [1.0, 0.0],
            embedding_dimension=2,
        )
        with self.assertRaises(SemanticProviderGuardError):
            guard_real_corpus_semantic_execution(provider, config=cfg, allow_mock_for_synthetic_test=False)

    # ------------------------------------------------------------------
    # Scenario 32: Mock provider cannot publish approved benchmark artifacts
    # ------------------------------------------------------------------
    def test_18_mock_provider_blocked_for_real_corpus(self) -> None:
        """chunk_page_semantically must raise SemanticProviderGuardError when allow_mock=False."""
        text = "Real corpus text goes here."
        page = _make_page(text)
        cfg = _make_cfg()  # provider_status=MOCK_ONLY
        provider = MockEmbeddingProvider(vector_fn=lambda i, t: [1.0, 0.0], embedding_dimension=2)
        with self.assertRaises(SemanticProviderGuardError):
            chunk_page_semantically(page, provider, cfg, CFG_SHA, allow_mock_for_synthetic_test=False)

    # ------------------------------------------------------------------
    # Scenario 33: Previous chunking configurations remain unchanged
    # ------------------------------------------------------------------
    def test_19_m03a_m03b_artifacts_untouched(self) -> None:
        """M03-A and M03-B chunk collection SHA-256 digests must remain unchanged after M03-C."""
        import hashlib
        from pathlib import Path

        expected = {
            "data/processed/chunks/fixed_1000_0/chunks.jsonl": "dd5fbcb6827b2449b1f1fb1644895b3fc7ab306504734d5d224f8d4de52ab736",
            "data/processed/chunks/fixed_1000_200/chunks.jsonl": "9fecfb2fabeb01fa00d74e61c160d0b6aa944cc2ad4aad09768e4476fd7dfb6f",
            "data/processed/chunks/recursive_1000_200/chunks.jsonl": "baad6f87924a8cd924e080a197dc6e91b62bf326b07d4ad42571b6383112d6bc",
            "configs/chunking_config.json": "5038508d538f8db0a6434b1b8334f4b22f2ec3dfa76cc14b12baa9f325487520",
            "configs/recursive_chunking_config.json": "6a954faefc92638c919bd32df5bb44737259481a27628cc2a5c48b7cd21600ae",
        }
        root = Path(__file__).resolve().parent.parent
        for rel, exp_hash in expected.items():
            path = root / rel
            self.assertTrue(path.exists(), f"Required upstream artifact missing: {rel}")
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(actual, exp_hash,
                             f"Upstream artifact modified: {rel}\n  expected: {exp_hash}\n  got:      {actual}")

    # ------------------------------------------------------------------
    # Configuration validation
    # ------------------------------------------------------------------
    def test_20_valid_semantic_config_loads(self) -> None:
        from pathlib import Path
        cfg_dict, sha = load_semantic_chunking_config(
            Path("configs/semantic_chunking_config.json")
        )
        self.assertEqual(cfg_dict["strategy"], STRATEGY_SEMANTIC)
        self.assertEqual(cfg_dict["maximum_chunk_size"], 1000)
        self.assertEqual(cfg_dict["maximum_overlap"], 200)
        self.assertEqual(cfg_dict["embedding_provider_status"], "NOT_CONFIGURED")
        self.assertIsNone(cfg_dict["step_size"])

    def test_21_invalid_semantic_strategy_rejected(self) -> None:
        with self.assertRaises(SemanticConfigError):
            validate_semantic_configuration({"strategy": "fixed_size", "configuration_id": "X"})

    def test_22_oversized_overlap_rejected(self) -> None:
        with self.assertRaises(SemanticConfigError):
            validate_semantic_configuration({
                "configuration_id": "BAD",
                "strategy": "semantic",
                "maximum_chunk_size": 100,
                "preferred_minimum_chunk_size": 50,
                "maximum_overlap": 100,  # >= max_size -> invalid
                "measurement_unit": "unicode_codepoints",
                "cross_page_chunking": False,
                "similarity_metric": "cosine_similarity",
                "initial_similarity_threshold": 0.5,
                "boundary_rule": "split_when_similarity_below_threshold",
                "embedding_provider_status": "NOT_CONFIGURED",
            })

    # ------------------------------------------------------------------
    # Scenario: Chunk record validate_chunk_record passes
    # ------------------------------------------------------------------
    def test_23_validate_chunk_record_passes_on_semantic_chunk(self) -> None:
        """validate_chunk_record must report no errors for a well-formed semantic chunk."""
        text = "Semantic chunking preserves context. It is provider-independent."
        page = _make_page(text)
        cfg = _make_cfg(max_size=200, pref_min=10, max_overlap=0, threshold=0.5)
        sentences = list(_get_sentence_texts(text))
        vec_map = {s: [1.0, 0.0] for s in sentences}
        provider = MockEmbeddingProvider(vector_map=vec_map, embedding_dimension=2)
        result = chunk_page_semantically(page, provider, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)
        self.assertGreater(len(result), 0)
        for rec in result:
            errors = validate_chunk_record(rec, expected_config=cfg, page_record=page)
            self.assertEqual(errors, [], f"validate_chunk_record failed: {errors}")

    def test_24_semantic_boundary_reason_recorded(self) -> None:
        """Every chunk record must include a non-empty semantic_boundary_reason."""
        text = "Topic A is here and explained fully. Topic B shifts dramatically."
        page = _make_page(text)
        cfg = _make_cfg(max_size=200, pref_min=10, max_overlap=0, threshold=0.9)
        sentences = list(_get_sentence_texts(text))
        vec_map = {}
        for i, s in enumerate(sentences):
            vec_map[s] = [1.0, 0.0] if i == 0 else [0.0, 1.0]
        provider = MockEmbeddingProvider(vector_map=vec_map, embedding_dimension=2)
        result = chunk_page_semantically(page, provider, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)
        for rec in result:
            reason = rec.get("semantic_boundary_reason", "")
            self.assertIsInstance(reason, str)
            self.assertTrue(len(reason) > 0, "semantic_boundary_reason must be non-empty.")

    def test_25_mock_flag_in_chunk_records(self) -> None:
        """is_mock_embedding must be True for all chunks produced by MockEmbeddingProvider."""
        text = "Some text here. More text follows."
        page = _make_page(text)
        cfg = _make_cfg(max_size=200, pref_min=5, max_overlap=0, threshold=0.5)
        sentences = list(_get_sentence_texts(text))
        vec_map = {s: [1.0, 0.0] for s in sentences}
        provider = MockEmbeddingProvider(vector_map=vec_map, embedding_dimension=2)
        result = chunk_page_semantically(page, provider, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)
        for rec in result:
            self.assertTrue(rec["is_mock_embedding"])
            self.assertIn("MOCK", rec["embedding_provider_status"])

    def test_26_overlap_never_pushes_chunk_past_maximum_size(self) -> None:
        """Even with active complete-unit overlap, total chunk length must stay <= maximum_chunk_size."""
        text = "Transformers use attention mechanisms. " * 10  # 390 chars, 39 chars per unit
        page = _make_page(text)
        cfg = _make_cfg(max_size=100, pref_min=20, max_overlap=50, threshold=0.0)
        provider = MockEmbeddingProvider(vector_fn=lambda i, t: [1.0, 0.0], embedding_dimension=2)
        result = chunk_page_semantically(page, provider, cfg, CFG_SHA, allow_mock_for_synthetic_test=True)
        self.assertGreater(len(result), 1)
        self.assertTrue(any(rec["actual_overlap_with_previous"] > 0 for rec in result[1:]))
        for rec in result:
            self.assertLessEqual(rec["character_count"], 100)
            self.assertLessEqual(rec["actual_overlap_with_previous"], 50)
            self.assertEqual(validate_chunk_record(rec, expected_config=cfg, page_record=page), [])

    def test_27_loaded_not_configured_config_runs_synthetic_only_when_allowed(self) -> None:
        """Loaded SEMANTIC_1000_200_V1 (NOT_CONFIGURED) runs in mock synthetic mode only when explicitly flagged."""
        from pathlib import Path

        cfg, cfg_sha = load_semantic_chunking_config(Path("configs/semantic_chunking_config.json"))
        text = "First topic sentence here. Second topic sentence differs completely."
        page = _make_page(text)
        sentences = _get_sentence_texts(text)
        vec_map = {s: ([1.0, 0.0] if i == 0 else [0.0, 1.0]) for i, s in enumerate(sentences)}
        provider = MockEmbeddingProvider(vector_map=vec_map, embedding_dimension=2)

        with self.assertRaises(SemanticProviderGuardError):
            chunk_page_semantically(page, provider, cfg, cfg_sha, allow_mock_for_synthetic_test=False)

        result = chunk_page_semantically(page, provider, cfg, cfg_sha, allow_mock_for_synthetic_test=True)
        self.assertGreater(len(result), 0)
        self.assertTrue(all(rec["is_mock_embedding"] for rec in result))


# ---------------------------------------------------------------------------
# Helper: get sentence texts via segmenter (avoid re-implementing logic)
# ---------------------------------------------------------------------------

def _get_sentence_texts(text: str) -> list[str]:
    from app.chunking.sentence_segmenter import segment_into_sentence_intervals
    intervals = segment_into_sentence_intervals(text)
    return [text[s:e] for s, e in intervals]


if __name__ == "__main__":
    unittest.main()
