"""Comprehensive synthetic and artifact-level tests for `app.preprocessing.text_preprocessor`."""

from __future__ import annotations

import copy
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

from app.ingestion.document_validator import build_manifest, calculate_sha256, write_manifest
from app.ingestion.pdf_extractor import extract_corpus
from app.preprocessing.text_preprocessor import (
    DEFAULT_CONFIG_PATH,
    PAGE_PREP_STATUS_CLEANED,
    PAGE_PREP_STATUS_CLEANED_WITH_WARNINGS,
    PAGE_PREP_STATUS_EMPTY,
    PREPROCESSING_ARTIFACT_NOT_READY,
    PREPROCESSING_ARTIFACT_VERIFIED,
    PreprocessingConfigError,
    PreprocessingError,
    PreprocessingWriteError,
    TransformationTracker,
    _apply_configured_pipeline,
    apply_unicode_normalization,
    convert_latin_ligatures,
    detect_unexpected_characters,
    handle_conservative_noise,
    load_and_validate_preprocessing_config,
    main as preprocessor_main,
    normalize_excessive_blank_lines,
    normalize_horizontal_whitespace,
    normalize_leading_trailing_whitespace,
    normalize_line_endings,
    preprocess_corpus,
    preprocess_page_record,
    recover_original_span,
    replace_non_breaking_spaces,
    resolve_safe_preprocessing_output_paths,
    validate_offset_mapping,
    verify_preprocessing_artifacts,
)

TESTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TESTS_DIR.parent


def _make_pdf_bytes(pages_text: list[str]) -> bytes:
    """Create minimal valid PDF bytes with given plain text strings for fixture setup."""
    writer = PdfWriter()
    font_dict = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
            NameObject("/Encoding"): NameObject("/WinAnsiEncoding"),
        }
    )
    font_ref = writer._add_object(font_dict)
    for text in pages_text:
        page = writer.add_blank_page(width=612, height=792)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
        safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 72 720 Td ({safe}) Tj ET".encode("latin-1", errors="replace"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


class TestTextPreprocessor(unittest.TestCase):
    """Test suite verifying all 30+ requirements for M02-C preprocessing."""

    def setUp(self) -> None:
        self.temp_dir = Path(
            tempfile.mkdtemp(prefix="_tmp_text_prep_", dir=str(TESTS_DIR))
        )
        self.raw_dir = self.temp_dir / "raw"
        self.processed_dir = self.temp_dir / "processed"
        self.extracted_dir = self.processed_dir / "extracted"
        self.prep_dir = self.processed_dir / "preprocessed"
        self.configs_dir = self.temp_dir / "configs"
        for d in (self.raw_dir, self.processed_dir, self.extracted_dir, self.prep_dir, self.configs_dir):
            d.mkdir(parents=True, exist_ok=True)

        self.config_path = self.configs_dir / "preprocessing_config.json"
        shutil.copy2(PROJECT_ROOT / DEFAULT_CONFIG_PATH, self.config_path)
        self.base_config, self.base_config_sha, _ = load_and_validate_preprocessing_config(
            self.config_path, workspace_root=PROJECT_ROOT
        )

        self.doc_manifest_path = self.processed_dir / "document_manifest.json"
        self.ext_pages_path = self.extracted_dir / "extracted_pages.jsonl"
        self.ext_manifest_path = self.extracted_dir / "extraction_manifest.json"

        self.prep_pages_path = self.prep_dir / "preprocessed_pages.jsonl"
        self.prep_manifest_path = self.prep_dir / "preprocessing_manifest.json"
        self.quality_report_path = self.prep_dir / "text_quality_report.json"

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _build_synthetic_extraction(self, custom_page_texts: dict[str, list[str]] | None = None) -> dict:
        """Create valid synthetic M01 + M02-B artifacts in self.temp_dir cleanly."""
        pdf_map = {
            "paper_alpha.pdf": _make_pdf_bytes(["Alpha page one", "Alpha page two"]),
            "glossary_beta.pdf": _make_pdf_bytes(["Beta glossary entry"]),
        }
        for fname, data in pdf_map.items():
            (self.raw_dir / fname).write_bytes(data)

        doc_manifest = build_manifest(self.raw_dir, workspace_root=PROJECT_ROOT)
        for doc in doc_manifest["documents"]:
            if doc["filename"] == "paper_alpha.pdf":
                doc["title"] = "Synthetic Alpha Paper"
                doc["publication_identifier"] = "arXiv:9999.0001"
        write_manifest(
            doc_manifest,
            self.doc_manifest_path,
            approved_output_dir=self.processed_dir,
            workspace_root=PROJECT_ROOT,
            raw_dir=self.raw_dir,
        )
        extract_corpus(
            manifest_path=self.doc_manifest_path,
            raw_dir=self.raw_dir,
            baseline_path=None,
            pages_jsonl_path=self.ext_pages_path,
            extraction_manifest_path=self.ext_manifest_path,
            approved_output_dir=self.extracted_dir,
            workspace_root=PROJECT_ROOT,
        )

        if custom_page_texts is not None:
            # Replace page texts while keeping extracted manifest + M01 integrity consistent.
            lines = [
                json.loads(line)
                for line in self.ext_pages_path.read_text(encoding="utf-8").splitlines()
            ]
            new_records = []
            by_doc_counts: dict[str, list[dict]] = {}
            for rec in lines:
                fn = rec["source_filename"]
                idx = rec["page_number"] - 1
                if fn in custom_page_texts and idx < len(custom_page_texts[fn]):
                    txt = custom_page_texts[fn][idx]
                    rec["text"] = txt
                    rec["character_count"] = len(txt)
                    rec["non_whitespace_character_count"] = sum(1 for c in txt if not c.isspace())
                    rec["word_count"] = len(txt.split())
                    rec["is_empty_or_whitespace"] = rec["non_whitespace_character_count"] == 0
                    rec["page_status"] = (
                        "EMPTY_OR_WHITESPACE" if rec["is_empty_or_whitespace"] else "EXTRACTED"
                    )
                    rec["text_sha256"] = hashlib.sha256(txt.encode("utf-8")).hexdigest()
                new_records.append(rec)
                by_doc_counts.setdefault(rec["document_id"], []).append(rec)

            raw_jsonl = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in new_records)
            self.ext_pages_path.write_bytes(raw_jsonl.encode("utf-8"))

            em = json.loads(self.ext_manifest_path.read_text(encoding="utf-8"))
            em["outputs"]["pages_jsonl"]["size_bytes"] = self.ext_pages_path.stat().st_size
            em["outputs"]["pages_jsonl"]["sha256"] = calculate_sha256(self.ext_pages_path)
            for d in em["documents"]:
                precs = by_doc_counts[d["document_id"]]
                d["total_characters"] = sum(r["character_count"] for r in precs)
                d["total_non_whitespace_characters"] = sum(
                    r["non_whitespace_character_count"] for r in precs
                )
                d["total_words"] = sum(r["word_count"] for r in precs)
                d["extracted_page_count"] = sum(1 for r in precs if not r["is_empty_or_whitespace"])
                d["empty_or_whitespace_page_count"] = sum(1 for r in precs if r["is_empty_or_whitespace"])
            self.ext_manifest_path.write_text(json.dumps(em, indent=2, ensure_ascii=False), encoding="utf-8")
        return doc_manifest

    def _run_corpus_preprocessing(self, **kwargs) -> dict:
        defaults = {
            "config_path": self.config_path,
            "extracted_pages_path": self.ext_pages_path,
            "extraction_manifest_path": self.ext_manifest_path,
            "document_manifest_path": self.doc_manifest_path,
            "baseline_path": None,
            "preprocessed_pages_path": self.prep_pages_path,
            "preprocessing_manifest_path": self.prep_manifest_path,
            "quality_report_path": self.quality_report_path,
            "approved_output_dir": self.prep_dir,
            "raw_dir": self.raw_dir,
            "extracted_dir": self.extracted_dir,
            "workspace_root": PROJECT_ROOT,
            "overwrite": False,
        }
        defaults.update(kwargs)
        return preprocess_corpus(**defaults)

    def test_01_normal_ascii_text_preserved(self) -> None:
        raw = "Dense Passage Retrieval improves open-domain QA accuracy cleanly."
        cleaned, span_map, counts = _apply_configured_pipeline(raw, self.base_config)
        self.assertEqual(cleaned, raw)
        self.assertEqual(counts["total_transformations"], 0)
        self.assertEqual(span_map["segments"], [[0, len(raw), 0, len(raw), "unchanged"]])

    def test_02_nfc_unicode_normalization_preserves_math(self) -> None:
        nfd = "Cafe\u0301 re\u0301sume\u0301 and \u03f5\u00b2"  # decomposed accents + lunate epsilon + ^2
        normed, segs, changes = apply_unicode_normalization(nfd, form="NFC")
        self.assertEqual(normed, "Café résumé and \u03f5\u00b2")
        self.assertEqual(changes, 3)
        self.assertEqual(len(normed), len(nfd) - 3)
        # NFC preserves lunate epsilon (\u03f5) and superscript 2 (\u00b2) without NFKC corruption
        self.assertIn("\u03f5", normed)
        self.assertIn("\u00b2", normed)

    def test_03_latin_ligature_conversion(self) -> None:
        raw = "bene\ufb01ts of \ufb02ow, o\ufb03ce, o\ufb04ine, e\ufb00ect, \ufb05y, \ufb06ate"
        converted, segs, cnt = convert_latin_ligatures(raw)
        self.assertEqual(converted, "benefits of flow, office, offline, effect, sty, state")
        self.assertEqual(cnt, 7)

    def test_04_non_breaking_space_replacement(self) -> None:
        raw = "ML\u00a0Fundamentals\u00a0| Google"
        cleaned, segs, cnt = replace_non_breaking_spaces(raw)
        self.assertEqual(cleaned, "ML Fundamentals | Google")
        self.assertEqual(cnt, 2)
        self.assertNotIn("\u00a0", cleaned)

    def test_05_repeated_horizontal_whitespace_preserves_indentation(self) -> None:
        raw = "Alpha    beta\t\tgamma   \n    indented  code   \t \nEnd  "
        cleaned, segs, counts = normalize_horizontal_whitespace(
            raw, collapse_tabs=True, preserve_indentation=True, trim_line_leading=False, trim_line_trailing=True
        )
        self.assertEqual(cleaned, "Alpha beta gamma\n    indented code\nEnd")
        self.assertGreater(counts["horizontal_whitespace_normalizations"], 0)
        self.assertGreater(counts["line_trailing_whitespace_trims"], 0)

    def test_06_paragraph_boundary_preservation(self) -> None:
        raw = "Paragraph one.\n\nParagraph two.\n\n\n\nParagraph three."
        cleaned, segs, collapses = normalize_excessive_blank_lines(raw, max_consecutive_blank_lines=1)
        self.assertEqual(cleaned, "Paragraph one.\n\nParagraph two.\n\nParagraph three.")
        self.assertEqual(collapses, 1)

    def test_07_crlf_and_cr_line_ending_normalization(self) -> None:
        raw = "Line1\r\nLine2\rLine3\nLine4"
        cleaned, segs, cnt = normalize_line_endings(raw)
        self.assertEqual(cleaned, "Line1\nLine2\nLine3\nLine4")
        self.assertEqual(cnt, 2)

    def test_08_scientific_symbol_preservation(self) -> None:
        raw = "Loss = \u2211\u1d62 p\u1d62 log q\u1d62 \u2248 \u221a(x \u00d7 y) \u2264 z \u2208 \u211d \u2192 \u221e \u00b1 0.05"
        cleaned, _, counts = _apply_configured_pipeline(raw, self.base_config)
        self.assertEqual(cleaned, raw)
        self.assertEqual(counts["total_transformations"], 0)

    def test_09_greek_letter_preservation(self) -> None:
        raw = "\u03b1, \u03b2, \u03b3, \u03b8, \u03bb, \u03c1, \u03c3, \u03f5, \u0394, \u03a9"
        cleaned, _, _ = _apply_configured_pipeline(raw, self.base_config)
        self.assertEqual(cleaned, raw)

    def test_10_superscript_and_subscript_preservation(self) -> None:
        raw = "x\u00b2 + y\u00b3 = z\u00b9; h\u209c = f(h\u209c\u208b\u2081, x\u2081)"
        cleaned, _, _ = _apply_configured_pipeline(raw, self.base_config)
        self.assertEqual(cleaned, raw)

    def test_11_technical_punctuation_preservation(self) -> None:
        raw = "BERT-base, \u201cself-attention,\u201d TF\u2013IDF / n-gram: [a_i, b_j] (Eq. 3)."
        cleaned, _, _ = _apply_configured_pipeline(raw, self.base_config)
        self.assertEqual(cleaned, raw)

    def test_12_url_and_citation_preservation(self) -> None:
        raw = "See https://arxiv.org/abs/1706.03762v7 and (Vaswani et al., 2017) [13, 24]."
        cleaned, _, _ = _apply_configured_pipeline(raw, self.base_config)
        self.assertEqual(cleaned, raw)

    def test_13_pua_detection_and_selective_preservation(self) -> None:
        # Configured glossary UI icon \ue5cf & \ue147 removed, while LaTeX math PUA \uf8ee/\uf8f9 & unknown \ue999 preserved
        raw = "Page Summary \ue5cf\n\ue147  Click\nv = \uf8ee 1 \uf8f9 and custom \ue999"
        page_rec = {
            "page_id": "doc_test_p0001",
            "document_id": "doc_test",
            "source_filename": "t.pdf",
            "source_relative_path": "data/raw/t.pdf",
            "source_sha256": "a" * 64,
            "page_number": 1,
            "total_document_pages": 1,
            "page_status": "EXTRACTED",
            "text": raw,
        }
        out, diag = preprocess_page_record(page_rec, self.base_config, self.base_config_sha)
        self.assertNotIn("\ue5cf", out["cleaned_text"])
        self.assertNotIn("\ue147", out["cleaned_text"])
        self.assertIn("\uf8ee", out["cleaned_text"])
        self.assertIn("\ue999", out["cleaned_text"])
        self.assertEqual(out["transformation_counts"]["pua_explicit_replacements"], 2)
        self.assertEqual(out["preprocessing_status"], PAGE_PREP_STATUS_CLEANED_WITH_WARNINGS)
        self.assertTrue(any("U+F8EE" in w for w in out["quality_warnings"]))
        self.assertTrue(any("U+E999" in w for w in out["quality_warnings"]))

    def test_14_unexpected_control_character_detection_and_jsonl_escaping(self) -> None:
        raw = "Gold 7 \x13 51.1\nRandom 7 \x17 47.0"
        page_rec = {
            "page_id": "doc_dpr_p0006",
            "document_id": "doc_dpr",
            "source_filename": "2020.emnlp-main.550.pdf",
            "source_relative_path": "data/raw/2020.emnlp-main.550.pdf",
            "source_sha256": "b" * 64,
            "page_number": 6,
            "total_document_pages": 13,
            "page_status": "EXTRACTED",
            "text": raw,
        }
        out, _ = preprocess_page_record(page_rec, self.base_config, self.base_config_sha)
        self.assertIn("\x13", out["cleaned_text"])
        self.assertIn("\x17", out["cleaned_text"])
        self.assertEqual(out["transformation_counts"]["unexpected_control_char_removals"], 0)
        self.assertTrue(any("U+0013" in w and "U+0017" in w for w in out["quality_warnings"]))
        serialized = json.dumps(out, ensure_ascii=False)
        self.assertIn("\\u0013", serialized)
        self.assertIn("\\u0017", serialized)

    def test_15_conservative_hyphenation_disabled_by_default(self) -> None:
        raw = "transduc-\ntion and sequence-\naligned models"
        cleaned, _, counts = _apply_configured_pipeline(raw, self.base_config)
        self.assertEqual(cleaned, raw)
        self.assertEqual(counts["aggressive_dehyphenations"], 0)
        anom = detect_unexpected_characters(raw)
        self.assertEqual(anom["hyphen_wrap_candidate_count"], 2)

        cfg_agg = copy.deepcopy(self.base_config)
        cfg_agg["enable_aggressive_dehyphenation"] = True
        cleaned_agg, _, counts_agg = _apply_configured_pipeline(raw, cfg_agg)
        self.assertEqual(cleaned_agg, "transduction and sequencealigned models")
        self.assertEqual(counts_agg["aggressive_dehyphenations"], 2)

    def test_16_empty_and_whitespace_only_input_handling(self) -> None:
        for raw in ("", "   \t\r\n  \n "):
            page_rec = {
                "page_id": "doc_empty_p0001",
                "document_id": "doc_empty",
                "source_filename": "e.pdf",
                "source_relative_path": "data/raw/e.pdf",
                "source_sha256": "c" * 64,
                "page_number": 1,
                "total_document_pages": 1,
                "page_status": "EMPTY_OR_WHITESPACE",
                "text": raw,
            }
            out, _ = preprocess_page_record(page_rec, self.base_config, self.base_config_sha)
            self.assertEqual(out["cleaned_text"], "")
            self.assertEqual(out["preprocessing_status"], PAGE_PREP_STATUS_EMPTY)
            self.assertEqual(
                validate_offset_mapping(out["span_mapping"], len(raw), 0),
                [],
            )

    def test_17_deterministic_preprocessing_output(self) -> None:
        raw = "  Re\u0301sume\u0301  bene\ufb01ts\u00a0here\r\n\r\n\r\n\ue147  Click  "
        c1, s1, tr1 = _apply_configured_pipeline(raw, self.base_config)
        c2, s2, tr2 = _apply_configured_pipeline(raw, self.base_config)
        self.assertEqual(c1, c2)
        self.assertEqual(s1, s2)
        self.assertEqual(tr1, tr2)

    def test_18_preprocessing_idempotency(self) -> None:
        raw = " \ue5cf Title\r\n\r\n\r\nFirst   e\ufb00ect\u00a0with e\u0301 and \ue147   icon\t\tbar  \n    code  line   \n "
        once, _, _ = _apply_configured_pipeline(raw, self.base_config)
        twice, _, counts_twice = _apply_configured_pipeline(once, self.base_config)
        self.assertEqual(once, twice)
        self.assertEqual(counts_twice["total_transformations"], 0)

    def test_19_document_id_and_page_id_and_metadata_preservation(self) -> None:
        doc_manifest = self._build_synthetic_extraction()
        res = self._run_corpus_preprocessing()
        records = [
            json.loads(line)
            for line in self.prep_pages_path.read_text(encoding="utf-8").splitlines()
        ]
        m01_ids = {d["document_id"] for d in doc_manifest["documents"]}
        self.assertEqual({r["document_id"] for r in records}, m01_ids)
        self.assertEqual(res["preprocessing_manifest"]["processed_counts"]["page_count"], 3)
        alpha_p1 = next(r for r in records if r["filename"] == "paper_alpha.pdf" and r["page_number"] == 1)
        self.assertEqual(alpha_p1["page_id"], f"{alpha_p1['document_id']}_p0001")
        self.assertEqual(alpha_p1["title"], "Synthetic Alpha Paper")
        self.assertEqual(alpha_p1["publication_identifier"], "arXiv:9999.0001")

    def test_20_one_to_many_offset_mapping(self) -> None:
        raw = "a\ufb01b\ufb03c"  # index 1='\ufb01'->'fi'(2), index 3='\ufb03'->'ffi'(3)
        cleaned, span_map, _ = _apply_configured_pipeline(raw, self.base_config)
        self.assertEqual(cleaned, "afibffic")
        self.assertEqual(validate_offset_mapping(span_map, len(raw), len(cleaned)), [])
        self.assertEqual(recover_original_span(span_map, 1, 3), (1, 2))   # "fi" -> "\ufb01"
        self.assertEqual(recover_original_span(span_map, 4, 7), (3, 4))   # "ffi" -> "\ufb03"
        # Sub-slice inside expanded ligature safely snaps to whole source ligature codepoint
        self.assertEqual(recover_original_span(span_map, 1, 2), (1, 2))   # "f" of "fi" -> "\ufb01"

    def test_21_many_to_one_offset_mapping(self) -> None:
        raw = "e\u0301\r\na   x"  # e+\u0301 (2->1), \r\n (2->1), "   " (3->1)
        cleaned, span_map, _ = _apply_configured_pipeline(raw, self.base_config)
        self.assertEqual(cleaned, "é\na x")
        self.assertEqual(validate_offset_mapping(span_map, len(raw), len(cleaned)), [])
        self.assertEqual(recover_original_span(span_map, 0, 1), (0, 2))   # "é" -> "e\u0301"
        self.assertEqual(recover_original_span(span_map, 1, 2), (2, 4))   # "\n" -> "\r\n"
        self.assertEqual(recover_original_span(span_map, 3, 4), (5, 8))   # " " -> "   "
        self.assertEqual(recover_original_span(span_map, 4, 5), (8, 9))   # "x" -> "x"

    def test_22_original_evidence_span_recovery_and_removed_prefix_suffix(self) -> None:
        raw = "  \ue5cfHello   \ufb01ne  world\ue147  "
        cleaned, span_map, _ = _apply_configured_pipeline(raw, self.base_config)
        self.assertEqual(cleaned, "Hello fine world")
        self.assertEqual(validate_offset_mapping(span_map, len(raw), len(cleaned)), [])
        w_start = cleaned.index("fine")
        w_end = w_start + len("fine")
        o_s, o_e = recover_original_span(span_map, w_start, w_end)
        self.assertEqual(raw[o_s:o_e], "\ufb01ne")
        o_full_s, o_full_e = recover_original_span(span_map, 0, len(cleaned))
        self.assertEqual(raw[o_full_s:o_full_e], "Hello   \ufb01ne  world")

    def test_23_transformation_count_correctness(self) -> None:
        tracker = TransformationTracker()
        tracker.add("latin_ligature_replacements", 3)
        tracker.add("nbsp_replacements", 2)
        d = tracker.to_dict()
        self.assertEqual(d["total_transformations"], 5)
        with self.assertRaises(KeyError):
            tracker.add("nonexistent", 1)
        with self.assertRaises(ValueError):
            tracker.add("nbsp_replacements", -1)

    def test_24_invalid_preprocessing_configuration_rejected(self) -> None:
        bad_cfg = copy.deepcopy(self.base_config)
        bad_cfg["unicode_normalization_form"] = "INVALID"
        self.config_path.write_text(json.dumps(bad_cfg), encoding="utf-8")
        with self.assertRaises(PreprocessingConfigError):
            load_and_validate_preprocessing_config(self.config_path, workspace_root=PROJECT_ROOT)

        bad_cfg2 = copy.deepcopy(self.base_config)
        bad_cfg2["lowercase_text"] = True
        self.config_path.write_text(json.dumps(bad_cfg2), encoding="utf-8")
        with self.assertRaises(PreprocessingConfigError):
            load_and_validate_preprocessing_config(self.config_path, workspace_root=PROJECT_ROOT)

    def test_25_input_artifact_hash_mismatch_rejected(self) -> None:
        self._build_synthetic_extraction()
        # Tamper M02-B extracted JSONL without updating extraction_manifest.json
        self.ext_pages_path.write_text(
            self.ext_pages_path.read_text(encoding="utf-8") + "\n",
            encoding="utf-8",
        )
        with self.assertRaises(PreprocessingError):
            self._run_corpus_preprocessing()

    def test_26_unsafe_output_path_rejection(self) -> None:
        unrelated_jsonl = self.prep_dir / "random.jsonl"
        unrelated_json = self.prep_dir / "random.json"
        unrelated_jsonl.write_text('{"other": 1}\n', encoding="utf-8")
        unrelated_json.write_text('{"other": 1}\n', encoding="utf-8")

        # Write into M02-B extracted dir blocked
        with self.assertRaises(PreprocessingWriteError):
            resolve_safe_preprocessing_output_paths(
                self.extracted_dir / "preprocessed_pages.jsonl",
                self.prep_manifest_path,
                self.quality_report_path,
                approved_output_dir=self.prep_dir,
                raw_dir=self.raw_dir,
                extracted_dir=self.extracted_dir,
                workspace_root=PROJECT_ROOT,
            )

        # Write outside workspace blocked
        with self.assertRaises(PreprocessingWriteError):
            resolve_safe_preprocessing_output_paths(
                PROJECT_ROOT.parent / "outside.jsonl",
                self.prep_manifest_path,
                self.quality_report_path,
                approved_output_dir=self.prep_dir,
                raw_dir=self.raw_dir,
                extracted_dir=self.extracted_dir,
                workspace_root=PROJECT_ROOT,
            )

        # Unrelated existing files protected EVEN with overwrite=True
        with self.assertRaises(PreprocessingWriteError):
            resolve_safe_preprocessing_output_paths(
                unrelated_jsonl,
                self.prep_manifest_path,
                self.quality_report_path,
                approved_output_dir=self.prep_dir,
                raw_dir=self.raw_dir,
                extracted_dir=self.extracted_dir,
                workspace_root=PROJECT_ROOT,
                overwrite=True,
            )
        with self.assertRaises(PreprocessingWriteError):
            resolve_safe_preprocessing_output_paths(
                self.prep_pages_path,
                unrelated_json,
                self.quality_report_path,
                approved_output_dir=self.prep_dir,
                raw_dir=self.raw_dir,
                extracted_dir=self.extracted_dir,
                workspace_root=PROJECT_ROOT,
                overwrite=True,
            )

    def test_27_partial_output_failure_cleanup(self) -> None:
        self._build_synthetic_extraction()
        with patch(
            "app.preprocessing.text_preprocessor._atomic_write_json",
            side_effect=OSError("Simulated disk failure writing JSON"),
        ):
            with self.assertRaises(PreprocessingWriteError):
                self._run_corpus_preprocessing()

        self.assertFalse(self.prep_pages_path.exists())
        self.assertFalse(self.prep_manifest_path.exists())
        self.assertFalse(self.quality_report_path.exists())
        self.assertEqual(list(self.prep_dir.glob("*.tmp")), [])

    def test_28_modified_and_stale_output_artifact_detection(self) -> None:
        self._build_synthetic_extraction()
        self._run_corpus_preprocessing()

        clean = verify_preprocessing_artifacts(
            self.prep_pages_path,
            self.prep_manifest_path,
            self.quality_report_path,
            config_path=self.config_path,
            extracted_pages_path=self.ext_pages_path,
            extraction_manifest_path=self.ext_manifest_path,
            document_manifest_path=self.doc_manifest_path,
            workspace_root=PROJECT_ROOT,
        )
        self.assertTrue(clean["verified"])
        self.assertEqual(clean["verification_status"], PREPROCESSING_ARTIFACT_VERIFIED)

        # Case A: modify output JSONL
        orig_out = self.prep_pages_path.read_text(encoding="utf-8")
        self.prep_pages_path.write_text(orig_out.replace("Alpha", "Omega"), encoding="utf-8")
        tampered = verify_preprocessing_artifacts(
            self.prep_pages_path,
            self.prep_manifest_path,
            self.quality_report_path,
            workspace_root=PROJECT_ROOT,
        )
        self.assertFalse(tampered["verified"])
        self.assertEqual(tampered["verification_status"], PREPROCESSING_ARTIFACT_NOT_READY)

        # Restore output JSONL, then verify stale config change is detected
        self.prep_pages_path.write_text(orig_out, encoding="utf-8")
        self.config_path.write_text(self.config_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        stale = verify_preprocessing_artifacts(
            self.prep_pages_path,
            self.prep_manifest_path,
            self.quality_report_path,
            config_path=self.config_path,
            workspace_root=PROJECT_ROOT,
        )
        self.assertFalse(stale["verified"])
        self.assertIn("stale", " ".join(stale["errors"]).lower())

    def test_29_manifest_statistics_reconcile_with_jsonl_totals(self) -> None:
        self._build_synthetic_extraction(
            custom_page_texts={
                "paper_alpha.pdf": [
                    "First   page with bene\ufb01ts\u00a0and e\u0301",
                    "Second\r\npage\n\n\n\nparagraph",
                ],
                "glossary_beta.pdf": ["\ue5cfGlossary\u00a0term"],
            }
        )
        res = self._run_corpus_preprocessing()
        manifest = res["preprocessing_manifest"]
        records = [
            json.loads(line)
            for line in self.prep_pages_path.read_text(encoding="utf-8").splitlines()
        ]
        stats = manifest["before_after_statistics"]
        self.assertEqual(stats["original_character_count"], sum(r["original_character_count"] for r in records))
        self.assertEqual(stats["cleaned_character_count"], sum(r["cleaned_character_count"] for r in records))
        self.assertEqual(stats["cleaned_word_count"], sum(r["cleaned_word_count"] for r in records))
        self.assertEqual(
            manifest["transformation_totals"]["latin_ligature_replacements"],
            sum(r["transformation_counts"]["latin_ligature_replacements"] for r in records),
        )

    def test_30_original_artifacts_untouched_and_cli_roundtrip(self) -> None:
        baseline_file = PROJECT_ROOT / "configs" / "frozen_corpus_baseline.json"
        doc_manifest_file = PROJECT_ROOT / "data" / "processed" / "document_manifest.json"
        ext_pages_file = PROJECT_ROOT / "data" / "processed" / "extracted" / "extracted_pages.jsonl"
        ext_manifest_file = PROJECT_ROOT / "data" / "processed" / "extracted" / "extraction_manifest.json"

        hashes_before = {
            f: calculate_sha256(f)
            for f in (baseline_file, doc_manifest_file, ext_pages_file, ext_manifest_file)
        }

        self._build_synthetic_extraction()
        with patch("sys.stdout", new_callable=io.StringIO):
            rc_run = preprocessor_main(
                [
                    "--config", str(self.config_path),
                    "--extracted-pages", str(self.ext_pages_path),
                    "--extraction-manifest", str(self.ext_manifest_path),
                    "--document-manifest", str(self.doc_manifest_path),
                    "--no-baseline",
                    "--pages-output", str(self.prep_pages_path),
                    "--manifest-output", str(self.prep_manifest_path),
                    "--quality-report-output", str(self.quality_report_path),
                    "--output-dir", str(self.prep_dir),
                    "--raw-dir", str(self.raw_dir),
                    "--extracted-dir", str(self.extracted_dir),
                    "--workspace-root", str(PROJECT_ROOT),
                ]
            )
            self.assertEqual(rc_run, 0)

            rc_ver = preprocessor_main(
                [
                    "--verify-only",
                    "--config", str(self.config_path),
                    "--extracted-pages", str(self.ext_pages_path),
                    "--extraction-manifest", str(self.ext_manifest_path),
                    "--document-manifest", str(self.doc_manifest_path),
                    "--pages-output", str(self.prep_pages_path),
                    "--manifest-output", str(self.prep_manifest_path),
                    "--quality-report-output", str(self.quality_report_path),
                    "--workspace-root", str(PROJECT_ROOT),
                ]
            )
            self.assertEqual(rc_ver, 0)

        for f, old_sha in hashes_before.items():
            self.assertEqual(calculate_sha256(f), old_sha)
