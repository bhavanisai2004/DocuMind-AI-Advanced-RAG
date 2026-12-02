"""Unit tests for M03-A chunk configuration contracts and fixed/overlapping slicing logic."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from app.chunking.chunk_contracts import (
    CHUNKING_SCHEMA_VERSION,
    EVIDENCE_STATUS_CONSERVATIVE_COVERING,
    EVIDENCE_STATUS_EXACT_DIRECT,
    EVIDENCE_STATUS_EXACT_SHIFTED,
    ChunkingConfigError,
    build_chunk_record,
    compute_configuration_sha256,
    generate_chunk_id,
    load_and_validate_chunking_config,
    sha256_text,
    validate_chunk_record,
    validate_single_chunk_configuration,
)
from app.chunking.fixed_size_chunker import (
    chunk_preprocessed_page_record,
    chunk_text_window_ranges,
    compute_page_interval_coverage,
    count_boundary_splits,
    reconstruct_page_from_chunks,
)

TESTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TESTS_DIR.parent


def _make_sample_page_record(
    text: str,
    *,
    document_id: str = "doc_sample_0001",
    page_number: int = 1,
    total_pages: int = 1,
    segments: list[list[object]] | None = None,
    orig_len: int | None = None,
    warnings: list[str] | None = None,
) -> dict[str, object]:
    """Create a schema-valid synthetic preprocessed page record for unit testing."""
    clean_len = len(text)
    if orig_len is None:
        orig_len = clean_len
    if segments is None:
        segments = [[0, orig_len, 0, clean_len, "unchanged"]] if (orig_len > 0 or clean_len > 0) else []
    return {
        "preprocessing_schema_version": "1.0.0",
        "preprocessing_config_version": "1.0.0",
        "preprocessing_config_sha256": "a" * 64,
        "document_id": document_id,
        "page_id": f"{document_id}_p{page_number:04d}",
        "filename": "sample.pdf",
        "source_filename": "sample.pdf",
        "relative_path": "data/raw/sample.pdf",
        "source_relative_path": "data/raw/sample.pdf",
        "source_sha256": "b" * 64,
        "page_number": page_number,
        "page_number_basis": "1_based_physical_pdf_page_index",
        "total_document_pages": total_pages,
        "title": "Sample Document",
        "title_verification_status": "INFERRED_FROM_FILENAME",
        "document_type": "research_paper",
        "publication_identifier": "arXiv:0000.00000",
        "source_url": "https://example.org/sample",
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
            "segment_count": len(segments),
            "removed_span_count": 0,
            "segments": segments,
        },
    }


class TestFixedSizeChunker(unittest.TestCase):
    """Focused unit tests covering config contracts, slicing math, Unicode, IDs, and coverage."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp(prefix="_tmp_chunk_unit_", dir=str(TESTS_DIR)))

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_01_valid_fixed_size_configuration(self) -> None:
        raw = {
            "configuration_id": "FIXED_1000_0_V1",
            "strategy": "fixed_size",
            "chunk_size": 1000,
            "chunk_overlap": 0,
            "measurement_unit": "unicode_codepoints",
            "cross_page_chunking": False,
        }
        validated = validate_single_chunk_configuration(raw)
        self.assertEqual(validated["step_size"], 1000)
        self.assertEqual(len(validated["configuration_sha256"]), 64)

    def test_02_valid_overlapping_configuration(self) -> None:
        raw = {
            "configuration_id": "FIXED_1000_200_V1",
            "strategy": "fixed_size_overlap",
            "chunk_size": 1000,
            "chunk_overlap": 200,
            "measurement_unit": "unicode_codepoints",
            "cross_page_chunking": False,
        }
        validated = validate_single_chunk_configuration(raw)
        self.assertEqual(validated["step_size"], 800)
        self.assertNotEqual(
            validated["configuration_sha256"],
            compute_configuration_sha256(
                {**raw, "configuration_id": "OTHER", "chunk_overlap": 0, "strategy": "fixed_size"}
            ),
        )

    def test_03_invalid_zero_or_negative_chunk_size(self) -> None:
        for bad_size in (0, -1, -500):
            with self.assertRaises(ChunkingConfigError):
                validate_single_chunk_configuration(
                    {
                        "configuration_id": "BAD_SIZE",
                        "strategy": "fixed_size",
                        "chunk_size": bad_size,
                        "chunk_overlap": 0,
                        "measurement_unit": "unicode_codepoints",
                        "cross_page_chunking": False,
                    }
                )
            with self.assertRaises(ChunkingConfigError):
                chunk_text_window_ranges(100, chunk_size=bad_size, chunk_overlap=0)

    def test_04_invalid_negative_overlap(self) -> None:
        with self.assertRaises(ChunkingConfigError):
            validate_single_chunk_configuration(
                {
                    "configuration_id": "NEG_OVERLAP",
                    "strategy": "fixed_size_overlap",
                    "chunk_size": 100,
                    "chunk_overlap": -1,
                    "measurement_unit": "unicode_codepoints",
                    "cross_page_chunking": False,
                }
            )
        with self.assertRaises(ChunkingConfigError):
            chunk_text_window_ranges(100, chunk_size=50, chunk_overlap=-5)

    def test_05_overlap_equal_to_or_greater_than_chunk_size(self) -> None:
        for bad_ov in (100, 101, 500):
            with self.assertRaises(ChunkingConfigError):
                validate_single_chunk_configuration(
                    {
                        "configuration_id": "OVERLAP_TOO_BIG",
                        "strategy": "fixed_size_overlap",
                        "chunk_size": 100,
                        "chunk_overlap": bad_ov,
                        "measurement_unit": "unicode_codepoints",
                        "cross_page_chunking": False,
                    }
                )

    def test_06_boolean_configuration_rejection(self) -> None:
        with self.assertRaises(ChunkingConfigError):
            validate_single_chunk_configuration(
                {
                    "configuration_id": "BOOL_SIZE",
                    "strategy": "fixed_size",
                    "chunk_size": True,
                    "chunk_overlap": 0,
                    "measurement_unit": "unicode_codepoints",
                    "cross_page_chunking": False,
                }
            )
        with self.assertRaises(ChunkingConfigError):
            validate_single_chunk_configuration(
                {
                    "configuration_id": "BOOL_OVERLAP",
                    "strategy": "fixed_size_overlap",
                    "chunk_size": 10,
                    "chunk_overlap": True,
                    "measurement_unit": "unicode_codepoints",
                    "cross_page_chunking": False,
                }
            )
        with self.assertRaises(ChunkingConfigError):
            validate_single_chunk_configuration(
                {
                    "configuration_id": "BOOL_CROSS_PAGE",
                    "strategy": "fixed_size",
                    "chunk_size": 10,
                    "chunk_overlap": 0,
                    "measurement_unit": "unicode_codepoints",
                    "cross_page_chunking": True,
                }
            )

    def test_07_empty_input_handling(self) -> None:
        cfg = validate_single_chunk_configuration(
            {
                "configuration_id": "FIXED_100_0_T",
                "strategy": "fixed_size",
                "chunk_size": 100,
                "chunk_overlap": 0,
                "measurement_unit": "unicode_codepoints",
                "cross_page_chunking": False,
            }
        )
        page = _make_sample_page_record("")
        chunks, diag = chunk_preprocessed_page_record(
            page, cfg, chunk_config_file_sha256="d" * 64, schema_version="1.0.0", config_version="1.0.0"
        )
        self.assertEqual(chunks, [])
        self.assertTrue(diag["is_empty_source_page"])
        self.assertEqual(diag["coverage"]["uncovered_characters"], 0)
        self.assertEqual(reconstruct_page_from_chunks(chunks, ""), [])

    def test_08_whitespace_only_input_preserved_and_accounted(self) -> None:
        cfg = validate_single_chunk_configuration(
            {
                "configuration_id": "FIXED_10_0_T",
                "strategy": "fixed_size",
                "chunk_size": 10,
                "chunk_overlap": 0,
                "measurement_unit": "unicode_codepoints",
                "cross_page_chunking": False,
            }
        )
        ws = "   \n\t  "
        page = _make_sample_page_record(ws)
        chunks, diag = chunk_preprocessed_page_record(
            page, cfg, chunk_config_file_sha256="d" * 64, schema_version="1.0.0", config_version="1.0.0"
        )
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["chunk_text"], ws)
        self.assertTrue(chunks[0]["is_empty_or_whitespace"])
        self.assertEqual(chunks[0]["word_count"], 0)
        self.assertTrue(diag["is_whitespace_only_source_page"])

    def test_09_text_shorter_than_chunk_size(self) -> None:
        self.assertEqual(chunk_text_window_ranges(45, chunk_size=100, chunk_overlap=0), [(0, 45)])
        self.assertEqual(chunk_text_window_ranges(45, chunk_size=100, chunk_overlap=20), [(0, 45)])

    def test_10_text_exactly_equal_to_chunk_size(self) -> None:
        self.assertEqual(chunk_text_window_ranges(100, chunk_size=100, chunk_overlap=0), [(0, 100)])
        self.assertEqual(chunk_text_window_ranges(100, chunk_size=100, chunk_overlap=20), [(0, 100)])

    def test_11_text_exceeding_chunk_size_by_one_character(self) -> None:
        self.assertEqual(
            chunk_text_window_ranges(101, chunk_size=100, chunk_overlap=0),
            [(0, 100), (100, 101)],
        )
        self.assertEqual(
            chunk_text_window_ranges(101, chunk_size=100, chunk_overlap=20),
            [(0, 100), (80, 101)],
        )

    def test_12_final_partial_chunk_preservation(self) -> None:
        ranges = chunk_text_window_ranges(234, chunk_size=100, chunk_overlap=0)
        self.assertEqual(ranges, [(0, 100), (100, 200), (200, 234)])
        self.assertEqual(ranges[-1][1] - ranges[-1][0], 34)

    def test_13_correct_non_overlapping_boundaries_and_reconstruction(self) -> None:
        text = "A" * 100 + "B" * 100 + "C" * 37
        cfg = validate_single_chunk_configuration(
            {
                "configuration_id": "FIXED_100_0",
                "strategy": "fixed_size",
                "chunk_size": 100,
                "chunk_overlap": 0,
                "measurement_unit": "unicode_codepoints",
                "cross_page_chunking": False,
            }
        )
        page = _make_sample_page_record(text)
        chunks, _ = chunk_preprocessed_page_record(
            page, cfg, chunk_config_file_sha256="d" * 64, schema_version="1.0.0", config_version="1.0.0"
        )
        self.assertEqual([(c["cleaned_start_offset"], c["cleaned_end_offset"]) for c in chunks], [(0, 100), (100, 200), (200, 237)])
        self.assertEqual(reconstruct_page_from_chunks(chunks, text), [])

    def test_14_correct_overlapping_boundaries_and_reconstruction(self) -> None:
        text = "".join(chr(65 + (i % 26)) for i in range(250))
        cfg = validate_single_chunk_configuration(
            {
                "configuration_id": "FIXED_100_20",
                "strategy": "fixed_size_overlap",
                "chunk_size": 100,
                "chunk_overlap": 20,
                "measurement_unit": "unicode_codepoints",
                "cross_page_chunking": False,
            }
        )
        page = _make_sample_page_record(text)
        chunks, diag = chunk_preprocessed_page_record(
            page, cfg, chunk_config_file_sha256="d" * 64, schema_version="1.0.0", config_version="1.0.0"
        )
        self.assertEqual(
            [(c["cleaned_start_offset"], c["cleaned_end_offset"]) for c in chunks],
            [(0, 100), (80, 180), (160, 250)],
        )
        self.assertEqual(chunks[0]["chunk_text"][-20:], chunks[1]["chunk_text"][:20])
        self.assertEqual(chunks[1]["chunk_text"][-20:], chunks[2]["chunk_text"][:20])
        self.assertEqual(diag["coverage"]["repeated_characters"], 40)
        self.assertEqual(reconstruct_page_from_chunks(chunks, text), [])

    def test_15_no_redundant_trailing_chunks(self) -> None:
        # 1800 = 1000 + 800: window 1 ends at 1800, so [1600, 1800) must NOT be emitted!
        self.assertEqual(
            chunk_text_window_ranges(1800, chunk_size=1000, chunk_overlap=200),
            [(0, 1000), (800, 1800)],
        )
        # 1000 == chunk_size with overlap=200: must emit single [0, 1000), never [800, 1000)
        self.assertEqual(
            chunk_text_window_ranges(1000, chunk_size=1000, chunk_overlap=200),
            [(0, 1000)],
        )

    def test_16_deterministic_and_configuration_specific_chunk_ids(self) -> None:
        id_a1 = generate_chunk_id(
            document_id="doc_1",
            page_id="doc_1_p0001",
            configuration_id="FIXED_1000_0_V1",
            configuration_sha256="1" * 64,
            cleaned_start_offset=0,
            cleaned_end_offset=500,
            chunk_text_sha256="9" * 64,
        )
        id_a2 = generate_chunk_id(
            document_id="doc_1",
            page_id="doc_1_p0001",
            configuration_id="FIXED_1000_0_V1",
            configuration_sha256="1" * 64,
            cleaned_start_offset=0,
            cleaned_end_offset=500,
            chunk_text_sha256="9" * 64,
        )
        id_b = generate_chunk_id(
            document_id="doc_1",
            page_id="doc_1_p0001",
            configuration_id="FIXED_1000_200_V1",
            configuration_sha256="2" * 64,
            cleaned_start_offset=0,
            cleaned_end_offset=500,
            chunk_text_sha256="9" * 64,
        )
        self.assertEqual(id_a1, id_a2)
        self.assertNotEqual(id_a1, id_b)

    def test_17_unicode_codepoint_offsets_and_unstripped_text_preservation(self) -> None:
        text = "  αβγ \u2211 🚀   \n  end  "
        cfg = validate_single_chunk_configuration(
            {
                "configuration_id": "UNI_8_2",
                "strategy": "fixed_size_overlap",
                "chunk_size": 8,
                "chunk_overlap": 2,
                "measurement_unit": "unicode_codepoints",
                "cross_page_chunking": False,
            }
        )
        page = _make_sample_page_record(text)
        chunks, _ = chunk_preprocessed_page_record(
            page, cfg, chunk_config_file_sha256="d" * 64, schema_version="1.0.0", config_version="1.0.0"
        )
        # Leading/trailing whitespace must remain intact!
        self.assertTrue(chunks[0]["chunk_text"].startswith("  αβγ"))
        self.assertTrue(chunks[-1]["chunk_text"].endswith("end  "))
        for ch in chunks:
            self.assertEqual(validate_chunk_record(ch, expected_config=cfg, page_record=page), [])

    def test_18_complete_coverage_and_boundary_split_counts(self) -> None:
        text = "First sentence ends cleanly. Second sentence continues right across boundary"
        ranges = chunk_text_window_ranges(len(text), chunk_size=28, chunk_overlap=0)
        cov = compute_page_interval_coverage(ranges, len(text))
        self.assertEqual(cov["uncovered_characters"], 0)
        self.assertEqual(cov["unique_covered_characters"], len(text))
        splits = count_boundary_splits(text, ranges)
        self.assertEqual(splits["internal_boundary_count"], len(ranges) - 1)
        self.assertGreaterEqual(splits["potential_sentence_boundary_splits"], 1)
