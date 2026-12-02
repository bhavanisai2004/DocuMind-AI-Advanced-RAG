"""Unit and end-to-end integration tests for M03-B recursive text chunking."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app.chunking.chunk_contracts import (
    CANONICAL_RECURSIVE_SEPARATORS,
    CHUNKING_ARTIFACT_NOT_READY,
    CHUNKING_ARTIFACT_VERIFIED,
    DEFAULT_CHUNKING_CONFIG_PATH,
    DEFAULT_RECURSIVE_CHUNKING_CONFIG_PATH,
    EVIDENCE_STATUS_CONSERVATIVE_COVERING,
    EVIDENCE_STATUS_EXACT_DIRECT,
    EVIDENCE_STATUS_EXACT_SHIFTED,
    ChunkingConfigError,
    ChunkingError,
    ChunkingWriteError,
    load_and_validate_chunking_config,
    resolve_safe_chunking_output_paths,
    sha256_text,
    validate_chunk_record,
    validate_single_chunk_configuration,
)
from app.chunking.chunking_pipeline import (
    compare_chunking_configurations,
    load_verified_runs_from_config,
    main as chunking_main,
    run_all_chunking_configurations,
    run_chunking_configuration,
    verify_chunking_artifacts,
)
from app.chunking.fixed_size_chunker import (
    compute_page_interval_coverage,
    reconstruct_page_from_chunks,
)
from app.chunking.recursive_chunker import (
    chunk_preprocessed_page_recursively,
    merge_and_overlap_leaf_units,
    recursive_split_interval,
)
from app.ingestion.document_validator import (
    build_manifest,
    calculate_sha256,
    create_frozen_baseline,
    write_manifest,
)
from app.ingestion.pdf_extractor import extract_corpus
from app.preprocessing.pipeline_validator import (
    validate_end_to_end_pipeline,
    write_data_readiness_report,
)
from app.preprocessing.text_preprocessor import DEFAULT_CONFIG_PATH, preprocess_corpus

TESTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TESTS_DIR.parent


def _make_recursive_cfg(chunk_size: int = 100, overlap: int = 20, cfg_id: str = "REC_TEST") -> dict[str, object]:
    """Build a valid recursive strategy configuration dictionary for unit tests."""
    return validate_single_chunk_configuration(
        {
            "configuration_id": cfg_id,
            "strategy": "recursive",
            "chunk_size": chunk_size,
            "chunk_overlap": overlap,
            "overlap_policy": "complete_units_up_to_target",
            "measurement_unit": "unicode_codepoints",
            "cross_page_chunking": False,
            "separator_hierarchy": [
                {"level": i + 1, "name": name}
                for i, name in enumerate(CANONICAL_RECURSIVE_SEPARATORS)
            ],
        }
    )


def _make_page(
    text: str,
    *,
    doc_id: str = "doc_rec_01",
    page_number: int = 1,
    total_pages: int = 1,
    warnings: list[str] | None = None,
) -> dict[str, object]:
    """Construct a schema-valid synthetic M02-C preprocessed page record."""
    n = len(text)
    segs = [[0, n, 0, n, "unchanged"]] if n > 0 else []
    return {
        "preprocessing_schema_version": "1.0.0",
        "preprocessing_config_version": "1.0.0",
        "preprocessing_config_sha256": "a" * 64,
        "document_id": doc_id,
        "page_id": f"{doc_id}_p{page_number:04d}",
        "filename": "rec_sample.pdf",
        "source_filename": "rec_sample.pdf",
        "relative_path": "data/raw/rec_sample.pdf",
        "source_relative_path": "data/raw/rec_sample.pdf",
        "source_sha256": "b" * 64,
        "page_number": page_number,
        "page_number_basis": "1_based_physical_pdf_page_index",
        "total_document_pages": total_pages,
        "title": "Recursive Sample",
        "title_verification_status": "INFERRED_FROM_FILENAME",
        "document_type": "research_paper",
        "publication_identifier": "arXiv:0000.00001",
        "source_url": "https://example.org/rec",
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
            "removed_span_count": 0,
            "segments": segs,
        },
    }


def _build_pdf(pages: list[str]) -> bytes:
    """Create minimal extractable PDF bytes strictly in memory via pypdf."""
    writer = PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
            NameObject("/Encoding"): NameObject("/WinAnsiEncoding"),
        }
    )
    font_ref = writer._add_object(font)
    for text in pages:
        page = writer.add_blank_page(width=612, height=792)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
        lines = text.splitlines() if text else [""]
        ops = ["BT", "/F1 12 Tf", "72 720 Td"]
        for i, ln in enumerate(lines):
            esc = ln.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            if i > 0:
                ops.append("0 -16 Td")
            ops.append(f"({esc}) Tj")
        ops.append("ET")
        stream = DecodedStreamObject()
        stream.set_data("\n".join(ops).encode("latin-1", errors="replace"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


class TestRecursiveChunker(unittest.TestCase):
    """Comprehensive unit and end-to-end integration tests for M03-B recursive chunking."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp(prefix="_tmp_rec_chunk_", dir=str(TESTS_DIR)))
        self.raw_dir = self.temp_dir / "raw"
        self.processed_dir = self.temp_dir / "processed"
        self.ext_dir = self.processed_dir / "extracted"
        self.prep_dir = self.processed_dir / "preprocessed"
        self.chunks_dir = self.processed_dir / "chunks"
        self.configs_dir = self.temp_dir / "configs"
        self.reports_dir = self.temp_dir / "reports"
        for d in (
            self.raw_dir,
            self.processed_dir,
            self.ext_dir,
            self.prep_dir,
            self.chunks_dir,
            self.configs_dir,
            self.reports_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

        self.doc_manifest_path = self.processed_dir / "document_manifest.json"
        self.baseline_path = self.configs_dir / "frozen_corpus_baseline.json"
        self.ext_pages_path = self.ext_dir / "extracted_pages.jsonl"
        self.ext_manifest_path = self.ext_dir / "extraction_manifest.json"
        self.prep_config_path = self.configs_dir / "preprocessing_config.json"
        shutil.copy2(PROJECT_ROOT / DEFAULT_CONFIG_PATH, self.prep_config_path)
        self.prep_pages_path = self.prep_dir / "preprocessed_pages.jsonl"
        self.prep_manifest_path = self.prep_dir / "preprocessing_manifest.json"
        self.qreport_path = self.prep_dir / "text_quality_report.json"
        self.readiness_path = self.reports_dir / "M02_DATA_READINESS_REPORT.json"
        self.fixed_cfg_path = self.configs_dir / "chunking_config.json"
        self.rec_cfg_path = self.configs_dir / "recursive_chunking_config.json"
        self.cmp_path = self.reports_dir / "M03-B_CHUNKING_COMPARISON.json"

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _prepare_temp_pipeline(
        self,
        pdf_specs: dict[str, list[str]],
        *,
        override_ext_texts: dict[str, list[str]] | None = None,
        chunk_size: int = 80,
        overlap: int = 20,
    ) -> None:
        for fname, pages in pdf_specs.items():
            (self.raw_dir / fname).write_bytes(_build_pdf(pages))

        man = build_manifest(self.raw_dir, workspace_root=PROJECT_ROOT, project_root=PROJECT_ROOT)
        write_manifest(man, self.doc_manifest_path, approved_output_dir=self.processed_dir, workspace_root=PROJECT_ROOT, raw_dir=self.raw_dir)
        create_frozen_baseline(
            self.doc_manifest_path,
            self.raw_dir,
            self.baseline_path,
            workspace_root=PROJECT_ROOT,
            approved_baseline_dir=self.configs_dir,
        )
        extract_corpus(
            manifest_path=self.doc_manifest_path,
            raw_dir=self.raw_dir,
            baseline_path=self.baseline_path,
            pages_jsonl_path=self.ext_pages_path,
            extraction_manifest_path=self.ext_manifest_path,
            approved_output_dir=self.ext_dir,
            workspace_root=PROJECT_ROOT,
        )
        if override_ext_texts:
            rows = [
                json.loads(ln)
                for ln in self.ext_pages_path.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            by_doc: dict[str, list[dict[str, object]]] = {}
            for r in rows:
                fn = r["source_filename"]
                pidx = r["page_number"] - 1
                if fn in override_ext_texts and pidx < len(override_ext_texts[fn]):
                    new_t = override_ext_texts[fn][pidx]
                    r["text"] = new_t
                    r["character_count"] = len(new_t)
                    r["non_whitespace_character_count"] = sum(1 for c in new_t if not c.isspace())
                    r["word_count"] = len(new_t.split())
                    r["is_empty_or_whitespace"] = r["non_whitespace_character_count"] == 0
                    r["page_status"] = "EMPTY_OR_WHITESPACE" if r["is_empty_or_whitespace"] else "EXTRACTED"
                    r["text_sha256"] = hashlib.sha256(new_t.encode("utf-8")).hexdigest()
                by_doc.setdefault(r["document_id"], []).append(r)

            with self.ext_pages_path.open("w", encoding="utf-8", newline="\n") as fh:
                for r in rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            em = json.loads(self.ext_manifest_path.read_text(encoding="utf-8"))
            em["outputs"]["pages_jsonl"]["sha256"] = calculate_sha256(self.ext_pages_path)
            em["outputs"]["pages_jsonl"]["size_bytes"] = self.ext_pages_path.stat().st_size
            em["summary"]["total_characters"] = sum(r["character_count"] for r in rows)
            em["summary"]["total_non_whitespace_characters"] = sum(r["non_whitespace_character_count"] for r in rows)
            em["summary"]["total_words"] = sum(r["word_count"] for r in rows)
            for d in em["documents"]:
                precs = by_doc[d["document_id"]]
                d["total_characters"] = sum(r["character_count"] for r in precs)
                d["total_non_whitespace_characters"] = sum(r["non_whitespace_character_count"] for r in precs)
                d["total_words"] = sum(r["word_count"] for r in precs)
            self.ext_manifest_path.write_text(json.dumps(em, indent=2, ensure_ascii=False), encoding="utf-8")

        preprocess_corpus(
            config_path=self.prep_config_path,
            extracted_pages_path=self.ext_pages_path,
            extraction_manifest_path=self.ext_manifest_path,
            document_manifest_path=self.doc_manifest_path,
            baseline_path=self.baseline_path,
            preprocessed_pages_path=self.prep_pages_path,
            preprocessing_manifest_path=self.prep_manifest_path,
            quality_report_path=self.qreport_path,
            approved_output_dir=self.prep_dir,
            raw_dir=self.raw_dir,
            extracted_dir=self.ext_dir,
            workspace_root=PROJECT_ROOT,
        )
        rep = validate_end_to_end_pipeline(
            raw_dir=self.raw_dir,
            document_manifest_path=self.doc_manifest_path,
            baseline_path=self.baseline_path,
            extracted_pages_path=self.ext_pages_path,
            extraction_manifest_path=self.ext_manifest_path,
            config_path=self.prep_config_path,
            preprocessed_pages_path=self.prep_pages_path,
            preprocessing_manifest_path=self.prep_manifest_path,
            quality_report_path=self.qreport_path,
            workspace_root=PROJECT_ROOT,
        )
        write_data_readiness_report(
            rep,
            self.readiness_path,
            approved_reports_dir=self.reports_dir,
            workspace_root=PROJECT_ROOT,
        )

        fixed_payload = {
            "chunking_config_version": "1.0.0",
            "chunking_schema_version": "1.0.0",
            "configurations": [
                {
                    "configuration_id": "FIXED_TEST_0",
                    "strategy": "fixed_size",
                    "chunk_size": chunk_size,
                    "chunk_overlap": 0,
                    "measurement_unit": "unicode_codepoints",
                    "cross_page_chunking": False,
                    "output_subdir": "fixed_0",
                },
                {
                    "configuration_id": "FIXED_TEST_OV",
                    "strategy": "fixed_size_overlap",
                    "chunk_size": chunk_size,
                    "chunk_overlap": overlap,
                    "measurement_unit": "unicode_codepoints",
                    "cross_page_chunking": False,
                    "output_subdir": "fixed_ov",
                },
            ],
        }
        rec_payload = {
            "schema_version": "1.0.0",
            "chunking_schema_version": "1.0.0",
            "chunking_config_version": "1.0.0",
            "configurations": [
                {
                    "configuration_id": "REC_TEST_OV",
                    "strategy": "recursive",
                    "chunk_size": chunk_size,
                    "chunk_overlap": overlap,
                    "overlap_policy": "complete_units_up_to_target",
                    "measurement_unit": "unicode_codepoints",
                    "cross_page_chunking": False,
                    "output_subdir": "rec_ov",
                    "separator_hierarchy": [
                        {"level": i + 1, "name": n}
                        for i, n in enumerate(CANONICAL_RECURSIVE_SEPARATORS)
                    ],
                }
            ],
        }
        self.fixed_cfg_path.write_text(json.dumps(fixed_payload, indent=2), encoding="utf-8")
        self.rec_cfg_path.write_text(json.dumps(rec_payload, indent=2), encoding="utf-8")

    # 1. Valid recursive configuration
    def test_01_valid_recursive_configuration(self) -> None:
        bundle, sha, _ = load_and_validate_chunking_config(
            PROJECT_ROOT / DEFAULT_RECURSIVE_CHUNKING_CONFIG_PATH,
            workspace_root=PROJECT_ROOT,
        )
        self.assertEqual(bundle["chunking_schema_version"], "1.0.0")
        self.assertEqual(len(sha), 64)
        cfg = bundle["configurations_by_id"]["RECURSIVE_1000_200_V1"]
        self.assertEqual(cfg["strategy"], "recursive")
        self.assertEqual(cfg["chunk_size"], 1000)
        self.assertEqual(cfg["chunk_overlap"], 200)
        self.assertIsNone(cfg["step_size"])

    # 2. Invalid configuration rejection
    def test_02_invalid_configuration_rejection(self) -> None:
        base = {
            "configuration_id": "BAD_REC",
            "strategy": "recursive",
            "chunk_size": 100,
            "chunk_overlap": 20,
            "overlap_policy": "complete_units_up_to_target",
            "measurement_unit": "unicode_codepoints",
            "cross_page_chunking": False,
            "separator_hierarchy": [{"level": i + 1, "name": n} for i, n in enumerate(CANONICAL_RECURSIVE_SEPARATORS)],
        }
        for mut in (
            {"overlap_policy": "partial_arbitrary"},
            {"separator_hierarchy": list(reversed(CANONICAL_RECURSIVE_SEPARATORS))},
            {"chunk_overlap": 100},
            {"chunk_size": True},
            {"cross_page_chunking": True},
        ):
            with self.assertRaises(ChunkingConfigError):
                validate_single_chunk_configuration({**base, **mut})

    # 3. Empty and whitespace-only text
    def test_03_empty_and_whitespace_only_text(self) -> None:
        cfg = _make_recursive_cfg(chunk_size=50, overlap=10)
        empty_chunks, empty_diag = chunk_preprocessed_page_recursively(
            _make_page(""), cfg, chunk_config_file_sha256="f" * 64, schema_version="1.0.0", config_version="1.0.0"
        )
        self.assertEqual(empty_chunks, [])
        self.assertTrue(empty_diag["is_empty_source_page"])

        ws = "  \n\t   "
        ws_chunks, ws_diag = chunk_preprocessed_page_recursively(
            _make_page(ws), cfg, chunk_config_file_sha256="f" * 64, schema_version="1.0.0", config_version="1.0.0"
        )
        self.assertEqual(len(ws_chunks), 1)
        self.assertEqual(ws_chunks[0]["chunk_text"], ws)
        self.assertTrue(ws_diag["is_whitespace_only_source_page"])

    # 4. Short page preservation
    def test_04_short_page_preservation(self) -> None:
        cfg = _make_recursive_cfg(chunk_size=100, overlap=20)
        txt = "Short paragraph preserved cleanly."
        chunks, _ = chunk_preprocessed_page_recursively(
            _make_page(txt), cfg, chunk_config_file_sha256="f" * 64, schema_version="1.0.0", config_version="1.0.0"
        )
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["chunk_text"], txt)
        self.assertEqual(chunks[0]["boundary_level_selected"], "page_end")

    # 5. Exact maximum chunk length
    def test_05_exact_maximum_chunk_length(self) -> None:
        cfg = _make_recursive_cfg(chunk_size=50, overlap=10)
        txt = "X" * 50
        chunks, _ = chunk_preprocessed_page_recursively(
            _make_page(txt), cfg, chunk_config_file_sha256="f" * 64, schema_version="1.0.0", config_version="1.0.0"
        )
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["character_count"], 50)

    # 6. Paragraph boundary preference
    def test_06_paragraph_boundary_preference(self) -> None:
        cfg = _make_recursive_cfg(chunk_size=60, overlap=10)
        p1 = "Paragraph one fits cleanly.\nSecond line stays inside.\n\n"
        p2 = "Paragraph two fits inside second chunk easily."
        txt = p1 + p2
        chunks, diag = chunk_preprocessed_page_recursively(
            _make_page(txt), cfg, chunk_config_file_sha256="f" * 64, schema_version="1.0.0", config_version="1.0.0"
        )
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0]["chunk_text"], p1)
        self.assertEqual(chunks[0]["boundary_level_selected"], "paragraph_boundary")
        self.assertEqual(diag["boundary_splits"]["mid_word_boundary_splits"], 0)

    # 7. Line boundary fallback
    def test_07_line_boundary_fallback(self) -> None:
        cfg = _make_recursive_cfg(chunk_size=45, overlap=5)
        l1 = "Line one has enough length here.\n"
        l2 = "Line two has no blank paragraph break."
        chunks, _ = chunk_preprocessed_page_recursively(
            _make_page(l1 + l2), cfg, chunk_config_file_sha256="f" * 64, schema_version="1.0.0", config_version="1.0.0"
        )
        self.assertEqual(chunks[0]["chunk_text"], l1)
        self.assertEqual(chunks[0]["boundary_level_selected"], "line_boundary")

    # 8. Sentence boundary fallback (including abbreviation / decimal safety!)
    def test_08_sentence_boundary_fallback(self) -> None:
        cfg = _make_recursive_cfg(chunk_size=65, overlap=10)
        s1 = "See Fig. 2 and A. Vaswani (e.g. 3.14 ratio) for attention. "
        s2 = "Sentence two begins right after that period cleanly."
        chunks, _ = chunk_preprocessed_page_recursively(
            _make_page(s1 + s2), cfg, chunk_config_file_sha256="f" * 64, schema_version="1.0.0", config_version="1.0.0"
        )
        self.assertEqual(chunks[0]["chunk_text"], s1)
        self.assertEqual(chunks[0]["boundary_level_selected"], "sentence_boundary")

    # 9. Word boundary fallback
    def test_09_word_boundary_fallback(self) -> None:
        cfg = _make_recursive_cfg(chunk_size=30, overlap=8)
        txt = "alpha beta gamma delta epsilon zeta eta theta iota"
        chunks, diag = chunk_preprocessed_page_recursively(
            _make_page(txt), cfg, chunk_config_file_sha256="f" * 64, schema_version="1.0.0", config_version="1.0.0"
        )
        self.assertEqual(diag["boundary_splits"]["mid_word_boundary_splits"], 0)
        self.assertEqual(chunks[0]["boundary_level_selected"], "word_whitespace_boundary")
        for c in chunks:
            self.assertLessEqual(c["character_count"], 30)

    # 10 & 11. Character fallback + oversized single words
    def test_10_11_character_fallback_and_oversized_single_word(self) -> None:
        cfg = _make_recursive_cfg(chunk_size=25, overlap=5)
        giant = "X" * 62
        txt = "lead " + giant + " tail"
        chunks, diag = chunk_preprocessed_page_recursively(
            _make_page(txt), cfg, chunk_config_file_sha256="f" * 64, schema_version="1.0.0", config_version="1.0.0"
        )
        self.assertGreaterEqual(diag["recursive_telemetry"]["character_fallback_invocations"], 1)
        for c in chunks:
            self.assertLessEqual(c["character_count"], 25)
        self.assertEqual(reconstruct_page_from_chunks(chunks, txt), [])

    # 12 & 13. Separator preservation & interval merging
    def test_12_13_separator_preservation_and_interval_merging(self) -> None:
        cfg = _make_recursive_cfg(chunk_size=70, overlap=15)
        txt = "P1 tiny.\n\nP2 tiny.\n\n" + "P3 fits when separated cleanly from prior tiny paragraphs."
        chunks, _ = chunk_preprocessed_page_recursively(
            _make_page(txt), cfg, chunk_config_file_sha256="f" * 64, schema_version="1.0.0", config_version="1.0.0"
        )
        # "P1 tiny.\n\nP2 tiny.\n\n" (20 chars <= 70) merges into Chunk 0 rather than fragmenting!
        self.assertEqual(chunks[0]["chunk_text"], "P1 tiny.\n\nP2 tiny.\n\n")
        self.assertEqual(reconstruct_page_from_chunks(chunks, txt), [])

    # 14. Overlap never exceeds target; oversized trailing unit produces <= target overlap
    def test_14_overlap_never_exceeds_target(self) -> None:
        cfg = _make_recursive_cfg(chunk_size=60, overlap=12)
        # Two long sentences > 12 chars each -> carrying even 1 exceeds overlap target=12, so overlap == 0!
        s1 = "First sentence exceeds overlap cap easily.\n"
        s2 = "Second sentence also longer than twelve chars."
        chunks, _ = chunk_preprocessed_page_recursively(
            _make_page(s1 + s2), cfg, chunk_config_file_sha256="f" * 64, schema_version="1.0.0", config_version="1.0.0"
        )
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[1]["actual_overlap_with_previous"], 0)
        for c in chunks:
            self.assertLessEqual(c["actual_overlap_with_previous"], 12)

    # 15 & 16. Forward progress under high overlap & no redundant trailing chunks
    def test_15_16_forward_progress_high_overlap_and_no_redundant_tail(self) -> None:
        leaves = [(0, 10, "word_whitespace_boundary"), (10, 20, "word_whitespace_boundary"), (20, 65, "paragraph_boundary")]
        # High overlap=45 vs chunk_size=50, followed by 45-char leaf [20, 65):
        # Overlap can at most carry (10, 20) len=10 because 10 + 45 = 55 > 50 -> prevents infinite loop / subset chunk!
        windows = merge_and_overlap_leaf_units(leaves, chunk_size=50, chunk_overlap=45)
        self.assertEqual(len(windows), 2)
        self.assertEqual(windows[0]["cleaned_end_offset"], 20)
        self.assertEqual(windows[1]["cleaned_start_offset"], 20)
        self.assertEqual(windows[1]["cleaned_end_offset"], 65)

    # 17, 18, 19, 20. Full coverage, exact slicing, Unicode offsets, deterministic IDs
    def test_17_to_20_coverage_exact_slicing_unicode_and_deterministic_ids(self) -> None:
        cfg = _make_recursive_cfg(chunk_size=35, overlap=12)
        txt = "  Intro αβγ \u2211 🚀.\n\nSecond paragraph has Unicode ∑ and keeps spaces intact!  "
        page = _make_page(txt)
        chunks_a, _ = chunk_preprocessed_page_recursively(
            page, cfg, chunk_config_file_sha256="f" * 64, schema_version="1.0.0", config_version="1.0.0"
        )
        chunks_b, _ = chunk_preprocessed_page_recursively(
            page, cfg, chunk_config_file_sha256="f" * 64, schema_version="1.0.0", config_version="1.0.0"
        )
        self.assertEqual([c["chunk_id"] for c in chunks_a], [c["chunk_id"] for c in chunks_b])
        cov = compute_page_interval_coverage(
            [(c["cleaned_start_offset"], c["cleaned_end_offset"]) for c in chunks_a], len(txt)
        )
        self.assertEqual(cov["uncovered_characters"], 0)
        for ch in chunks_a:
            self.assertEqual(ch["chunk_text"], txt[ch["cleaned_start_offset"]:ch["cleaned_end_offset"]])
            self.assertEqual(validate_chunk_record(ch, expected_config=cfg, page_record=page), [])

    # 21 & 22. End-to-end evidence recovery (direct, shifted, conservative) + warning propagation
    def test_21_22_evidence_recovery_and_warning_propagation(self) -> None:
        txt = (
            "Untouched introductory sentence exceeds eighty chars to occupy direct chunk cleanly here. "
            + "Contains \ufb01xed \ufb02ow ligatures and  spaces and vector glyph \uf8ee and control \u0017.\n\n"
            + "Pure shifted trailing paragraph stays aligned one to one at shifted offset coordinates cleanly."
        )
        self._prepare_temp_pipeline(
            {"rec_ev.pdf": ["placeholder"]},
            override_ext_texts={"rec_ev.pdf": [txt]},
            chunk_size=85,
            overlap=20,
        )
        rec_run = run_chunking_configuration(
            "REC_TEST_OV",
            config_path=self.rec_cfg_path,
            preprocessed_pages_path=self.prep_pages_path,
            preprocessing_manifest_path=self.prep_manifest_path,
            quality_report_path=self.qreport_path,
            preprocessing_config_path=self.prep_config_path,
            extracted_pages_path=self.ext_pages_path,
            extraction_manifest_path=self.ext_manifest_path,
            document_manifest_path=self.doc_manifest_path,
            baseline_path=self.baseline_path,
            readiness_report_path=self.readiness_path,
            approved_chunks_dir=self.chunks_dir,
            workspace_root=PROJECT_ROOT,
        )
        rows = [
            json.loads(ln)
            for ln in rec_run["chunks_jsonl_path"].read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        statuses = {r["evidence_mapping_status"] for r in rows}
        self.assertIn(EVIDENCE_STATUS_EXACT_DIRECT, statuses)
        self.assertIn(EVIDENCE_STATUS_CONSERVATIVE_COVERING, statuses)
        self.assertIn(EVIDENCE_STATUS_EXACT_SHIFTED, statuses)
        self.assertTrue(all(r["has_inherited_quality_warnings"] for r in rows))
        self.assertEqual(rec_run["manifest"]["inherited_warning_summary"]["pages_with_inherited_warnings_count"], 1)

    # 23. Stale or modified artifact rejection
    def test_23_stale_or_modified_artifact_rejection(self) -> None:
        self._prepare_temp_pipeline(
            {"stale_rec.pdf": ["Recursive verification tampering scenario with multiple sentences. Another sentence here."]},
            chunk_size=50,
            overlap=10,
        )
        run = run_chunking_configuration(
            "REC_TEST_OV",
            config_path=self.rec_cfg_path,
            preprocessed_pages_path=self.prep_pages_path,
            preprocessing_manifest_path=self.prep_manifest_path,
            quality_report_path=self.qreport_path,
            preprocessing_config_path=self.prep_config_path,
            extracted_pages_path=self.ext_pages_path,
            extraction_manifest_path=self.ext_manifest_path,
            document_manifest_path=self.doc_manifest_path,
            baseline_path=self.baseline_path,
            readiness_report_path=self.readiness_path,
            approved_chunks_dir=self.chunks_dir,
            workspace_root=PROJECT_ROOT,
        )
        # Tamper manifest count -> verify fails
        man = json.loads(run["chunking_manifest_path"].read_text(encoding="utf-8"))
        man["processed_counts"]["chunk_count"] = 777
        run["chunking_manifest_path"].write_text(json.dumps(man, indent=2), encoding="utf-8")
        ver = verify_chunking_artifacts(
            "REC_TEST_OV",
            run["chunks_jsonl_path"],
            run["chunking_manifest_path"],
            config_path=self.rec_cfg_path,
            preprocessed_pages_path=self.prep_pages_path,
            preprocessing_manifest_path=self.prep_manifest_path,
            quality_report_path=self.qreport_path,
            preprocessing_config_path=self.prep_config_path,
            extracted_pages_path=self.ext_pages_path,
            extraction_manifest_path=self.ext_manifest_path,
            document_manifest_path=self.doc_manifest_path,
            baseline_path=self.baseline_path,
            readiness_report_path=self.readiness_path,
            workspace_root=PROJECT_ROOT,
        )
        self.assertFalse(ver["verified"])
        self.assertEqual(ver["verification_status"], CHUNKING_ARTIFACT_NOT_READY)

    # 24. Safe output publication & rollback cleanup on failure
    def test_24_safe_output_publication_and_cleanup(self) -> None:
        self._prepare_temp_pipeline({"safe_rec.pdf": ["Safe recursive publication test sentence."]})
        with self.assertRaises(ChunkingWriteError):
            resolve_safe_chunking_output_paths(
                self.prep_dir / "chunks.jsonl",
                self.chunks_dir / "chunking_manifest.json",
                approved_chunks_dir=self.chunks_dir,
                raw_dir=self.raw_dir,
                extracted_dir=self.ext_dir,
                preprocessed_dir=self.prep_dir,
                workspace_root=PROJECT_ROOT,
            )
        with patch("app.chunking.chunking_pipeline._atomic_write_json", side_effect=OSError("io fail")):
            with self.assertRaises(OSError):
                run_chunking_configuration(
                    "REC_TEST_OV",
                    config_path=self.rec_cfg_path,
                    preprocessed_pages_path=self.prep_pages_path,
                    preprocessing_manifest_path=self.prep_manifest_path,
                    quality_report_path=self.qreport_path,
                    preprocessing_config_path=self.prep_config_path,
                    extracted_pages_path=self.ext_pages_path,
                    extraction_manifest_path=self.ext_manifest_path,
                    document_manifest_path=self.doc_manifest_path,
                    baseline_path=self.baseline_path,
                    readiness_report_path=self.readiness_path,
                    approved_chunks_dir=self.chunks_dir,
                    workspace_root=PROJECT_ROOT,
                )
        self.assertEqual([p for p in self.chunks_dir.rglob("*") if p.is_file()], [])

    # 25. Existing M03-A preservation + 3-way CLI comparison
    def test_25_m03a_preservation_and_three_way_comparison_cli(self) -> None:
        self._prepare_temp_pipeline(
            {
                "three_way.pdf": [
                    "First paragraph discusses transformers cleanly. Second sentence concludes.\n\n"
                    "Second paragraph continues with structured content for comparison."
                ]
            },
            chunk_size=75,
            overlap=20,
        )
        # First run M03-A equivalent two fixed configs
        m03a = run_all_chunking_configurations(
            config_path=self.fixed_cfg_path,
            preprocessed_pages_path=self.prep_pages_path,
            preprocessing_manifest_path=self.prep_manifest_path,
            quality_report_path=self.qreport_path,
            preprocessing_config_path=self.prep_config_path,
            extracted_pages_path=self.ext_pages_path,
            extraction_manifest_path=self.ext_manifest_path,
            document_manifest_path=self.doc_manifest_path,
            baseline_path=self.baseline_path,
            readiness_report_path=self.readiness_path,
            approved_chunks_dir=self.chunks_dir,
            approved_reports_dir=self.reports_dir,
            workspace_root=PROJECT_ROOT,
            write_comparison=False,
        )
        m03a_hashes_before = {
            r["configuration_id"]: (r["chunks_jsonl_sha256"], r["chunking_manifest_sha256"])
            for r in m03a["runs"]
        }

        cli_args = [
            "--config", str(self.rec_cfg_path),
            "--compare-existing-config", str(self.fixed_cfg_path),
            "--preprocessed-pages", str(self.prep_pages_path),
            "--preprocessing-manifest", str(self.prep_manifest_path),
            "--quality-report", str(self.qreport_path),
            "--preprocessing-config", str(self.prep_config_path),
            "--extracted-pages", str(self.ext_pages_path),
            "--extraction-manifest", str(self.ext_manifest_path),
            "--document-manifest", str(self.doc_manifest_path),
            "--baseline", str(self.baseline_path),
            "--readiness-report", str(self.readiness_path),
            "--chunks-dir", str(self.chunks_dir),
            "--reports-dir", str(self.reports_dir),
            "--comparison-output", str(self.cmp_path),
        ]
        with patch("sys.stdout", new_callable=io.StringIO) as out_buf:
            rc = chunking_main(cli_args)
        self.assertEqual(rc, 0, msg=out_buf.getvalue())
        self.assertTrue(self.cmp_path.is_file())

        cmp_data = json.loads(self.cmp_path.read_text(encoding="utf-8"))
        self.assertEqual(
            cmp_data["configurations_compared"],
            ["FIXED_TEST_0", "FIXED_TEST_OV", "REC_TEST_OV"],
        )
        self.assertIn("recursive_boundary_analysis", cmp_data["structural_metrics_by_configuration"]["REC_TEST_OV"])

        # M03-A hashes remain bit-for-bit untouched after running M03-B + 3-way comparison!
        verified_a = load_verified_runs_from_config(
            self.fixed_cfg_path,
            preprocessed_pages_path=self.prep_pages_path,
            preprocessing_manifest_path=self.prep_manifest_path,
            quality_report_path=self.qreport_path,
            preprocessing_config_path=self.prep_config_path,
            extracted_pages_path=self.ext_pages_path,
            extraction_manifest_path=self.ext_manifest_path,
            document_manifest_path=self.doc_manifest_path,
            baseline_path=self.baseline_path,
            readiness_report_path=self.readiness_path,
            chunks_dir=self.chunks_dir,
            workspace_root=PROJECT_ROOT,
        )
        m03a_hashes_after = {
            r["configuration_id"]: (r["chunks_jsonl_sha256"], r["chunking_manifest_sha256"])
            for r in verified_a
        }
        self.assertEqual(m03a_hashes_before, m03a_hashes_after)
