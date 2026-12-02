"""Unit and integration-style synthetic tests for `app.ingestion.pdf_extractor`."""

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
from pypdf.errors import PyPdfError
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app.ingestion.document_validator import build_manifest, calculate_sha256, write_manifest
from app.ingestion.pdf_extractor import (
    ARTIFACT_STATUS_NOT_READY,
    ARTIFACT_STATUS_VERIFIED,
    CORPUS_STATUS_EXTRACTED_OK,
    CORPUS_STATUS_EXTRACTED_WITH_WARNINGS,
    CORPUS_STATUS_PARTIALLY_EXTRACTED,
    DOC_STATUS_ENCRYPTED_OR_UNSUPPORTED,
    DOC_STATUS_EXTRACTED,
    DOC_STATUS_EXTRACTED_WITH_EMPTY_PAGES,
    DOC_STATUS_PARSING_FAILED,
    DOC_STATUS_PARTIAL_PAGE_FAILURES,
    DOC_STATUS_RESOURCE_LIMIT_EXCEEDED,
    DOC_STATUS_SOURCE_INTEGRITY_MISMATCH,
    EXTRACTION_SCHEMA_VERSION,
    ExtractionError,
    ExtractionLimits,
    ExtractionWriteError,
    PAGE_STATUS_EMPTY_OR_WHITESPACE,
    PAGE_STATUS_EXTRACTED,
    PAGE_STATUS_FAILED,
    extract_corpus,
    extract_pdf_document,
    generate_page_id,
    main as extractor_main,
    resolve_safe_extraction_output_paths,
    verify_extraction_artifacts,
)

TESTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TESTS_DIR.parent


def _build_synthetic_pdf_bytes(
    pages_text: list[str | None],
    *,
    metadata: dict[str, str] | None = None,
    password: str | None = None,
) -> bytes:
    """Create a valid PDF in memory using `pypdf.PdfWriter` with optional text pages."""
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
        if text is not None:
            resources = DictionaryObject(
                {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
            )
            page[NameObject("/Resources")] = resources
            lines = text.splitlines() if text else [""]
            ops = ["BT", "/F1 12 Tf", "72 720 Td"]
            for idx, line in enumerate(lines):
                safe = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
                if idx > 0:
                    ops.append("0 -16 Td")
                ops.append(f"({safe}) Tj")
            ops.append("ET")
            stream = DecodedStreamObject()
            stream.set_data("\n".join(ops).encode("latin-1", errors="replace"))
            stream_ref = writer._add_object(stream)
            page[NameObject("/Contents")] = stream_ref

    if metadata:
        writer.add_metadata(metadata)
    if password is not None:
        writer.encrypt(password)

    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


class TestPdfExtractor(unittest.TestCase):
    """Comprehensive synthetic test suite for M02-B page-level extraction."""

    def setUp(self) -> None:
        self.temp_dir = Path(
            tempfile.mkdtemp(prefix="_tmp_pdf_extractor_", dir=str(TESTS_DIR))
        )
        self.raw_dir = self.temp_dir / "raw"
        self.processed_dir = self.temp_dir / "processed"
        self.extracted_dir = self.processed_dir / "extracted"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.extracted_dir.mkdir(parents=True, exist_ok=True)

        self.manifest_path = self.processed_dir / "document_manifest.json"
        self.pages_jsonl_path = self.extracted_dir / "extracted_pages.jsonl"
        self.extraction_manifest_path = self.extracted_dir / "extraction_manifest.json"

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _write_pdf_and_manifest(
        self,
        pdf_specs: dict[str, bytes],
        *,
        manifest_overrides: dict | None = None,
    ) -> dict:
        for filename, payload in pdf_specs.items():
            (self.raw_dir / filename).write_bytes(payload)

        manifest = build_manifest(
            self.raw_dir,
            workspace_root=PROJECT_ROOT,
        )
        if manifest_overrides:
            manifest.update(manifest_overrides)
        write_manifest(
            manifest,
            self.manifest_path,
            approved_output_dir=self.processed_dir,
            workspace_root=PROJECT_ROOT,
            raw_dir=self.raw_dir,
        )
        return manifest

    def _run_corpus_extraction(self, **kwargs) -> dict:
        defaults = {
            "manifest_path": self.manifest_path,
            "raw_dir": self.raw_dir,
            "baseline_path": None,
            "pages_jsonl_path": self.pages_jsonl_path,
            "extraction_manifest_path": self.extraction_manifest_path,
            "approved_output_dir": self.extracted_dir,
            "workspace_root": PROJECT_ROOT,
            "overwrite": False,
        }
        defaults.update(kwargs)
        return extract_corpus(**defaults)

    def _read_jsonl_records(self, jsonl_path: Path | None = None) -> list[dict]:
        path = self.pages_jsonl_path if jsonl_path is None else jsonl_path
        lines = path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines]

    def test_01_single_page_valid_pdf_extraction(self) -> None:
        """Extract a single-page valid PDF preserving provenance and unverified metadata."""
        pdf_bytes = _build_synthetic_pdf_bytes(
            ["Attention Is All You Need"],
            metadata={"/Title": "Synthetic Transformer Note", "/Author": "Author One"},
        )
        manifest = self._write_pdf_and_manifest({"single_paper.pdf": pdf_bytes})
        doc = manifest["documents"][0]

        result = self._run_corpus_extraction()
        ext_manifest = result["extraction_manifest"]
        records = self._read_jsonl_records()

        self.assertEqual(ext_manifest["extraction_schema_version"], EXTRACTION_SCHEMA_VERSION)
        self.assertEqual(ext_manifest["extraction_run_status"], CORPUS_STATUS_EXTRACTED_OK)
        self.assertTrue(ext_manifest["ready_for_downstream_m02c"])
        self.assertFalse(ext_manifest["text_cleaning_applied"])
        self.assertEqual(len(records), 1)

        page = records[0]
        self.assertEqual(page["document_id"], doc["document_id"])
        self.assertEqual(page["source_sha256"], doc["sha256"])
        self.assertEqual(page["source_filename"], "single_paper.pdf")
        self.assertEqual(page["page_number"], 1)
        self.assertEqual(page["page_number_basis"], "1_based_physical_pdf_page_index")
        self.assertEqual(page["page_id"], f"{doc['document_id']}_p0001")
        self.assertEqual(page["page_status"], PAGE_STATUS_EXTRACTED)
        self.assertIn("Attention Is All You Need", page["text"])
        self.assertEqual(page["character_count"], len(page["text"]))
        self.assertEqual(page["word_count"], len(page["text"].split()))

        doc_summary = ext_manifest["documents"][0]
        self.assertEqual(doc_summary["extraction_status"], DOC_STATUS_EXTRACTED)
        self.assertEqual(
            doc_summary["embedded_metadata"]["authority"],
            "UNVERIFIED_EMBEDDED_METADATA",
        )
        self.assertFalse(doc_summary["embedded_metadata"]["authoritative"])
        self.assertEqual(
            doc_summary["embedded_metadata"]["fields"].get("title"),
            "Synthetic Transformer Note",
        )

    def test_02_multipage_pdf_physical_1_based_numbering(self) -> None:
        """Multi-page PDF extraction preserves strict 1-based physical page ordering."""
        pdf_bytes = _build_synthetic_pdf_bytes(
            ["Page One Alpha", "Page Two Beta", "Page Three Gamma", "Page Four Delta"]
        )
        manifest = self._write_pdf_and_manifest({"multi.pdf": pdf_bytes})
        doc_id = manifest["documents"][0]["document_id"]

        self._run_corpus_extraction()
        records = self._read_jsonl_records()

        self.assertEqual(len(records), 4)
        self.assertEqual([r["page_number"] for r in records], [1, 2, 3, 4])
        self.assertEqual(
            [r["page_id"] for r in records],
            [
                f"{doc_id}_p0001",
                f"{doc_id}_p0002",
                f"{doc_id}_p0003",
                f"{doc_id}_p0004",
            ],
        )
        self.assertTrue(all(r["total_document_pages"] == 4 for r in records))
        self.assertIn("Gamma", records[2]["text"])

    def test_03_generate_page_id_stability_and_validation(self) -> None:
        """`generate_page_id` is deterministic and rejects invalid IDs or non-positive pages."""
        pid1 = generate_page_id("doc_alpha_1234abcd", 7)
        pid2 = generate_page_id("doc_alpha_1234abcd", 7)
        self.assertEqual(pid1, pid2)
        self.assertEqual(pid1, "doc_alpha_1234abcd_p0007")
        self.assertEqual(generate_page_id("doc_alpha_1234abcd", 10000), "doc_alpha_1234abcd_p10000")

        with self.assertRaises(ValueError):
            generate_page_id("", 1)
        with self.assertRaises(ValueError):
            generate_page_id("doc_a", 0)
        with self.assertRaises(ValueError):
            generate_page_id("doc_a", -2)
        with self.assertRaises(ValueError):
            generate_page_id("doc_a", True)  # type: ignore[arg-type]

    def test_04_uncleaned_text_and_counts_preserved(self) -> None:
        """Exact `pypdf` output including spaces/newlines is preserved without cleaning."""
        pdf_bytes = _build_synthetic_pdf_bytes(["Line1  Spaced\n   Indented  "])
        manifest = self._write_pdf_and_manifest({"uncleaned.pdf": pdf_bytes})
        doc = manifest["documents"][0]

        class _FakePage:
            def extract_text(self, extraction_mode: str = "plain") -> str:
                return "  Leading and  multi   spaces\nTrailing  "

        class _FakeReader:
            is_encrypted = False
            metadata = None
            pages = [_FakePage()]

        with patch("app.ingestion.pdf_extractor.PdfReader", return_value=_FakeReader()):
            doc_summary, page_records = extract_pdf_document(
                doc,
                self.raw_dir,
                workspace_root=PROJECT_ROOT,
            )

        self.assertEqual(doc_summary["extraction_status"], DOC_STATUS_EXTRACTED)
        self.assertEqual(page_records[0]["text"], "  Leading and  multi   spaces\nTrailing  ")
        self.assertEqual(page_records[0]["character_count"], len("  Leading and  multi   spaces\nTrailing  "))
        self.assertEqual(page_records[0]["word_count"], 5)
        expected_non_ws = sum(1 for c in "  Leading and  multi   spaces\nTrailing  " if not c.isspace())
        self.assertEqual(page_records[0]["non_whitespace_character_count"], expected_non_ws)

    def test_05_blank_and_whitespace_pages_flagged_without_false_ocr_claim(self) -> None:
        """Empty or whitespace pages emit warnings and `EMPTY_OR_WHITESPACE` status cleanly."""
        pdf_bytes = _build_synthetic_pdf_bytes(["Readable First Page", None, "   \t  ", "Page Four"])
        self._write_pdf_and_manifest({"with_blanks.pdf": pdf_bytes})

        result = self._run_corpus_extraction()
        ext_manifest = result["extraction_manifest"]
        records = self._read_jsonl_records()

        self.assertEqual(ext_manifest["extraction_run_status"], CORPUS_STATUS_EXTRACTED_WITH_WARNINGS)
        self.assertTrue(ext_manifest["ready_for_downstream_m02c"])
        self.assertEqual(
            [r["page_status"] for r in records],
            [
                PAGE_STATUS_EXTRACTED,
                PAGE_STATUS_EMPTY_OR_WHITESPACE,
                PAGE_STATUS_EMPTY_OR_WHITESPACE,
                PAGE_STATUS_EXTRACTED,
            ],
        )
        doc_summary = ext_manifest["documents"][0]
        self.assertEqual(doc_summary["extraction_status"], DOC_STATUS_EXTRACTED_WITH_EMPTY_PAGES)
        self.assertEqual(doc_summary["empty_page_numbers"], [2, 3])
        self.assertTrue(doc_summary["warnings"])
        self.assertIn("unverified", doc_summary["warnings"][0].lower())

    def test_06_corrupt_and_missing_pdf_recorded_without_crashing_valid_docs(self) -> None:
        """A corrupt PDF or missing file fails locally while valid PDFs still extract."""
        valid_bytes = _build_synthetic_pdf_bytes(["Healthy PDF Content"])
        corrupt_bytes = b"%PDF-1.4\n1 0 obj << /Broken >>\n%%EOF\n"
        missing_later_bytes = _build_synthetic_pdf_bytes(["Will Be Removed"])

        self._write_pdf_and_manifest(
            {
                "a_corrupt.pdf": corrupt_bytes,
                "b_missing.pdf": missing_later_bytes,
                "c_healthy.pdf": valid_bytes,
            }
        )
        (self.raw_dir / "b_missing.pdf").unlink()

        result = self._run_corpus_extraction()
        ext_manifest = result["extraction_manifest"]
        by_name = {d["filename"]: d for d in ext_manifest["documents"]}
        records = self._read_jsonl_records()

        self.assertEqual(ext_manifest["extraction_run_status"], CORPUS_STATUS_PARTIALLY_EXTRACTED)
        self.assertFalse(ext_manifest["ready_for_downstream_m02c"])
        self.assertEqual(by_name["a_corrupt.pdf"]["extraction_status"], DOC_STATUS_PARSING_FAILED)
        self.assertEqual(by_name["b_missing.pdf"]["extraction_status"], DOC_STATUS_SOURCE_INTEGRITY_MISMATCH)
        self.assertEqual(by_name["c_healthy.pdf"]["extraction_status"], DOC_STATUS_EXTRACTED)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["source_filename"], "c_healthy.pdf")

    def test_07_encrypted_pdf_rejected_without_password_bypass(self) -> None:
        """Encrypted PDFs are skipped with `ENCRYPTED_OR_UNSUPPORTED` without decryption."""
        encrypted_bytes = _build_synthetic_pdf_bytes(["Top Secret Text"], password="open_sesame")
        healthy_bytes = _build_synthetic_pdf_bytes(["Open Document"])

        self._write_pdf_and_manifest(
            {
                "encrypted.pdf": encrypted_bytes,
                "open.pdf": healthy_bytes,
            }
        )

        result = self._run_corpus_extraction()
        ext_manifest = result["extraction_manifest"]
        by_name = {d["filename"]: d for d in ext_manifest["documents"]}
        records = self._read_jsonl_records()

        self.assertEqual(
            by_name["encrypted.pdf"]["extraction_status"],
            DOC_STATUS_ENCRYPTED_OR_UNSUPPORTED,
        )
        self.assertEqual(by_name["encrypted.pdf"]["recorded_page_records"], 0)
        self.assertEqual(by_name["open.pdf"]["extraction_status"], DOC_STATUS_EXTRACTED)
        self.assertEqual(len(records), 1)

    def test_08_source_hash_mismatch_rejected(self) -> None:
        """Altering a PDF on disk after manifest generation is caught via SHA-256 verification."""
        original_bytes = _build_synthetic_pdf_bytes(["Original Text"])
        tampered_bytes = _build_synthetic_pdf_bytes(["Tampered Text!"])
        self._write_pdf_and_manifest({"tampered.pdf": original_bytes})
        (self.raw_dir / "tampered.pdf").write_bytes(tampered_bytes)

        result = self._run_corpus_extraction()
        doc_summary = result["extraction_manifest"]["documents"][0]
        self.assertEqual(doc_summary["extraction_status"], DOC_STATUS_SOURCE_INTEGRITY_MISMATCH)
        self.assertFalse(doc_summary["source_integrity_verified"])
        self.assertEqual(self._read_jsonl_records(), [])

    def test_09_unsafe_input_path_and_symlink_rejected(self) -> None:
        """Traversal `relative_path` or linked input files are blocked safely."""
        valid_bytes = _build_synthetic_pdf_bytes(["Sample Content"])
        manifest = self._write_pdf_and_manifest({"normal.pdf": valid_bytes})

        bad_record = dict(manifest["documents"][0])
        bad_record["relative_path"] = "../outside.pdf"
        doc_summary, pages = extract_pdf_document(
            bad_record, self.raw_dir, workspace_root=PROJECT_ROOT
        )
        self.assertEqual(doc_summary["extraction_status"], DOC_STATUS_SOURCE_INTEGRITY_MISMATCH)
        self.assertEqual(pages, [])

        with patch("app.ingestion.pdf_extractor._is_link_or_reparse_point") as link_mock:
            link_mock.side_effect = lambda p: p.name == "normal.pdf"
            doc_summary2, pages2 = extract_pdf_document(
                manifest["documents"][0], self.raw_dir, workspace_root=PROJECT_ROOT
            )
            self.assertEqual(doc_summary2["extraction_status"], DOC_STATUS_SOURCE_INTEGRITY_MISMATCH)
            self.assertEqual(pages2, [])

    def test_10_unsafe_output_paths_and_unrelated_file_protection(self) -> None:
        """Output protection blocks raw dir, escapes, protected names, and unrelated overwrites."""
        unrelated_jsonl = self.extracted_dir / "notes.jsonl"
        unrelated_manifest = self.extracted_dir / "notes.json"
        unrelated_jsonl.write_text('{"unrelated": true}\n', encoding="utf-8")
        unrelated_manifest.write_text('{"unrelated": true}\n', encoding="utf-8")

        # Inside raw dir
        with self.assertRaises(ExtractionWriteError):
            resolve_safe_extraction_output_paths(
                self.raw_dir / "extracted_pages.jsonl",
                self.raw_dir / "extraction_manifest.json",
                approved_output_dir=self.extracted_dir,
                raw_dir=self.raw_dir,
                workspace_root=PROJECT_ROOT,
            )

        # Outside workspace
        with self.assertRaises(ExtractionWriteError):
            resolve_safe_extraction_output_paths(
                PROJECT_ROOT.parent / "escape_pages.jsonl",
                self.extraction_manifest_path,
                approved_output_dir=self.extracted_dir,
                raw_dir=self.raw_dir,
                workspace_root=PROJECT_ROOT,
            )

        # Protected exact filename
        with self.assertRaises(ExtractionWriteError):
            resolve_safe_extraction_output_paths(
                self.pages_jsonl_path,
                self.extracted_dir / "document_manifest.json",
                approved_output_dir=self.extracted_dir,
                raw_dir=self.raw_dir,
                workspace_root=PROJECT_ROOT,
            )

        # Unrelated existing files protected EVEN with overwrite=True
        with self.assertRaises(ExtractionWriteError):
            resolve_safe_extraction_output_paths(
                unrelated_jsonl,
                self.extraction_manifest_path,
                approved_output_dir=self.extracted_dir,
                raw_dir=self.raw_dir,
                workspace_root=PROJECT_ROOT,
                overwrite=True,
            )
        with self.assertRaises(ExtractionWriteError):
            resolve_safe_extraction_output_paths(
                self.pages_jsonl_path,
                unrelated_manifest,
                approved_output_dir=self.extracted_dir,
                raw_dir=self.raw_dir,
                workspace_root=PROJECT_ROOT,
                overwrite=True,
            )

        # Recognized files refuse overwrite=False, allow overwrite=True
        pdf_bytes = _build_synthetic_pdf_bytes(["One"])
        self._write_pdf_and_manifest({"one.pdf": pdf_bytes})
        self._run_corpus_extraction(overwrite=False)

        with self.assertRaises(FileExistsError):
            self._run_corpus_extraction(overwrite=False)

        rerun = self._run_corpus_extraction(overwrite=True)
        self.assertEqual(rerun["artifact_verification"]["verification_status"], ARTIFACT_STATUS_VERIFIED)

    def test_11_mocked_mid_document_page_extraction_error_recovery(self) -> None:
        """An exception on one page records `PAGE_EXTRACTION_FAILED` without losing sibling pages."""
        pdf_bytes = _build_synthetic_pdf_bytes(["P1", "P2", "P3"])
        self._write_pdf_and_manifest({"partial_fail.pdf": pdf_bytes})

        class _PageOK:
            def __init__(self, txt: str) -> None:
                self._txt = txt

            def extract_text(self, extraction_mode: str = "plain") -> str:
                return self._txt

        class _PageBoom:
            def extract_text(self, extraction_mode: str = "plain") -> str:
                raise PyPdfError("Simulated corrupt content stream on page 2")

        class _MockReader:
            is_encrypted = False
            metadata = None
            pages = [_PageOK("Page 1 OK"), _PageBoom(), _PageOK("Page 3 OK")]

        with patch("app.ingestion.pdf_extractor.PdfReader", return_value=_MockReader()):
            result = self._run_corpus_extraction()

        ext_manifest = result["extraction_manifest"]
        records = self._read_jsonl_records()

        self.assertEqual(ext_manifest["extraction_run_status"], CORPUS_STATUS_PARTIALLY_EXTRACTED)
        self.assertFalse(ext_manifest["ready_for_downstream_m02c"])
        self.assertEqual(
            ext_manifest["documents"][0]["extraction_status"],
            DOC_STATUS_PARTIAL_PAGE_FAILURES,
        )
        self.assertEqual(ext_manifest["documents"][0]["failed_page_numbers"], [2])
        self.assertEqual(
            [r["page_status"] for r in records],
            [PAGE_STATUS_EXTRACTED, PAGE_STATUS_FAILED, PAGE_STATUS_EXTRACTED],
        )
        self.assertIn("PyPdfError", records[1]["extraction_error"])

    def test_12_resource_limits_enforced(self) -> None:
        """File size, page count, total corpus pages, and page character limits are enforced."""
        pdf_three_pages = _build_synthetic_pdf_bytes(["A", "B", "C"])
        manifest = self._write_pdf_and_manifest({"bounded.pdf": pdf_three_pages})
        doc = manifest["documents"][0]

        # Max file size exceeded
        summary_size, pages_size = extract_pdf_document(
            doc,
            self.raw_dir,
            workspace_root=PROJECT_ROOT,
            limits=ExtractionLimits(max_file_size_bytes=10),
        )
        self.assertEqual(summary_size["extraction_status"], DOC_STATUS_RESOURCE_LIMIT_EXCEEDED)
        self.assertEqual(pages_size, [])

        # Max pages per document exceeded
        summary_pages, pages_pages = extract_pdf_document(
            doc,
            self.raw_dir,
            workspace_root=PROJECT_ROOT,
            limits=ExtractionLimits(max_pages_per_document=2),
        )
        self.assertEqual(summary_pages["extraction_status"], DOC_STATUS_RESOURCE_LIMIT_EXCEEDED)
        self.assertEqual(pages_pages, [])

        # Max total pages budget exceeded
        summary_budget, pages_budget = extract_pdf_document(
            doc,
            self.raw_dir,
            workspace_root=PROJECT_ROOT,
            remaining_total_pages=2,
        )
        self.assertEqual(summary_budget["extraction_status"], DOC_STATUS_RESOURCE_LIMIT_EXCEEDED)
        self.assertEqual(pages_budget, [])

        # Max page chars exceeded
        pdf_long = _build_synthetic_pdf_bytes(["Hello Longer Text"])
        manifest_long = self._write_pdf_and_manifest({"long_page.pdf": pdf_long})
        long_doc = next(
            d for d in manifest_long["documents"] if d["filename"] == "long_page.pdf"
        )
        summary_chars, page_char_records = extract_pdf_document(
            long_doc,
            self.raw_dir,
            workspace_root=PROJECT_ROOT,
            limits=ExtractionLimits(max_page_chars=5),
        )
        self.assertEqual(summary_chars["extraction_status"], DOC_STATUS_PARTIAL_PAGE_FAILURES)
        self.assertEqual(page_char_records[0]["page_status"], PAGE_STATUS_FAILED)

    def test_13_unicode_filename_and_utf8_jsonl_serialization(self) -> None:
        """Filenames with spaces and Unicode (`\u00a0`, accented letters) serialize cleanly as UTF-8."""
        unicode_name = "Glossary \u00a0_\u00a0 R\u00e9sum\u00e9.pdf"
        pdf_bytes = _build_synthetic_pdf_bytes(["Caf\u00e9 résumé overview"])
        self._write_pdf_and_manifest({unicode_name: pdf_bytes})

        result = self._run_corpus_extraction()
        records = self._read_jsonl_records()

        self.assertEqual(result["artifact_verification"]["verification_status"], ARTIFACT_STATUS_VERIFIED)
        self.assertEqual(records[0]["source_filename"], unicode_name)
        self.assertIn("Café", records[0]["text"])

    def test_14_manifest_summary_counts_match_jsonl_totals(self) -> None:
        """Manifest summary counts match per-document aggregates and written JSONL records."""
        pdf_a = _build_synthetic_pdf_bytes(["Alpha beta gamma", None])
        pdf_b = _build_synthetic_pdf_bytes(["Delta epsilon"])
        self._write_pdf_and_manifest({"a.pdf": pdf_a, "b.pdf": pdf_b})

        result = self._run_corpus_extraction()
        summary = result["extraction_manifest"]["summary"]
        records = self._read_jsonl_records()

        self.assertEqual(summary["document_count"], 2)
        self.assertEqual(summary["total_physical_pages"], 3)
        self.assertEqual(summary["total_page_records_written"], 3)
        self.assertEqual(summary["extracted_nonempty_page_count"], 2)
        self.assertEqual(summary["empty_or_whitespace_page_count"], 1)
        self.assertEqual(summary["failed_page_count"], 0)
        self.assertEqual(summary["unique_page_id_count"], 3)
        self.assertEqual(summary["total_characters"], sum(r["character_count"] for r in records))
        self.assertEqual(summary["total_words"], sum(r["word_count"] for r in records))

    def test_15_failed_manifest_write_cleans_up_fresh_jsonl(self) -> None:
        """If manifest publication fails on a fresh run, orphan JSONL and temp files are removed."""
        pdf_bytes = _build_synthetic_pdf_bytes(["Cleanup test"])
        self._write_pdf_and_manifest({"cleanup.pdf": pdf_bytes})

        with patch(
            "app.ingestion.pdf_extractor._atomic_write_json",
            side_effect=OSError("Simulated disk write failure"),
        ):
            with self.assertRaises(ExtractionWriteError):
                self._run_corpus_extraction()

        self.assertFalse(self.pages_jsonl_path.exists())
        self.assertFalse(self.extraction_manifest_path.exists())
        remaining_tmps = list(self.extracted_dir.glob("*.tmp"))
        self.assertEqual(remaining_tmps, [])

    def test_16_verify_extraction_artifacts_detects_missing_tampered_and_stale(self) -> None:
        """Artifact verifier rejects missing files, tampered JSONL bytes, duplicate IDs, and stale manifests."""
        pdf_bytes = _build_synthetic_pdf_bytes(["Verifiable page text"])
        self._write_pdf_and_manifest({"verify.pdf": pdf_bytes})
        self._run_corpus_extraction()

        clean_check = verify_extraction_artifacts(
            self.pages_jsonl_path,
            self.extraction_manifest_path,
            document_manifest_path=self.manifest_path,
            workspace_root=PROJECT_ROOT,
        )
        self.assertTrue(clean_check["verified"])
        self.assertEqual(clean_check["verification_status"], ARTIFACT_STATUS_VERIFIED)

        # Case A: tamper JSONL content
        original_jsonl = self.pages_jsonl_path.read_text(encoding="utf-8")
        self.pages_jsonl_path.write_text(
            original_jsonl.replace("Verifiable", "Tampered!!"),
            encoding="utf-8",
        )
        tamper_check = verify_extraction_artifacts(
            self.pages_jsonl_path,
            self.extraction_manifest_path,
            workspace_root=PROJECT_ROOT,
        )
        self.assertFalse(tamper_check["verified"])
        self.assertEqual(tamper_check["verification_status"], ARTIFACT_STATUS_NOT_READY)

        # Restore JSONL, then verify stale document_manifest.json detection
        self.pages_jsonl_path.write_text(original_jsonl, encoding="utf-8")

        # Case B2: duplicate page_id injected into JSONL fails verification
        dup_jsonl = original_jsonl + original_jsonl
        self.pages_jsonl_path.write_text(dup_jsonl, encoding="utf-8")
        dup_check = verify_extraction_artifacts(
            self.pages_jsonl_path,
            self.extraction_manifest_path,
            workspace_root=PROJECT_ROOT,
        )
        self.assertFalse(dup_check["verified"])
        self.assertIn("duplicate page_id", " ".join(dup_check["errors"]).lower())

        # Restore JSONL, then verify stale document_manifest.json detection
        self.pages_jsonl_path.write_text(original_jsonl, encoding="utf-8")
        self.manifest_path.write_text(
            self.manifest_path.read_text(encoding="utf-8") + "\n",
            encoding="utf-8",
        )
        stale_check = verify_extraction_artifacts(
            self.pages_jsonl_path,
            self.extraction_manifest_path,
            document_manifest_path=self.manifest_path,
            workspace_root=PROJECT_ROOT,
        )
        self.assertFalse(stale_check["verified"])
        self.assertIn("stale", " ".join(stale_check["errors"]).lower())

        # Case C: missing JSONL
        self.pages_jsonl_path.unlink()
        missing_check = verify_extraction_artifacts(
            self.pages_jsonl_path,
            self.extraction_manifest_path,
            workspace_root=PROJECT_ROOT,
        )
        self.assertFalse(missing_check["verified"])

    def test_17_unready_manifest_rejected_and_frozen_files_untouched(self) -> None:
        """Unready corpus manifests are rejected cleanly, and frozen baseline/manifest are never altered."""
        baseline_file = PROJECT_ROOT / "configs" / "frozen_corpus_baseline.json"
        prod_manifest_file = PROJECT_ROOT / "data" / "processed" / "document_manifest.json"
        before_baseline_sha = calculate_sha256(baseline_file)
        before_manifest_sha = calculate_sha256(prod_manifest_file)

        pdf_bytes = _build_synthetic_pdf_bytes(["Unready corpus test"])
        self._write_pdf_and_manifest(
            {"unready.pdf": pdf_bytes},
            manifest_overrides={"corpus_preliminary_ready": False},
        )

        with self.assertRaises(ExtractionError):
            self._run_corpus_extraction()

        self.assertEqual(calculate_sha256(baseline_file), before_baseline_sha)
        self.assertEqual(calculate_sha256(prod_manifest_file), before_manifest_sha)

    def test_18_cli_entrypoint_extract_and_verify_only(self) -> None:
        """CLI runs extraction and `--verify-only` cleanly inside an approved temp directory."""
        pdf_bytes = _build_synthetic_pdf_bytes(["CLI Test Page"])
        self._write_pdf_and_manifest({"cli.pdf": pdf_bytes})

        with patch("sys.stdout", new_callable=io.StringIO):
            rc_extract = extractor_main(
                [
                    "--manifest",
                    str(self.manifest_path),
                    "--raw-dir",
                    str(self.raw_dir),
                    "--no-baseline",
                    "--pages-output",
                    str(self.pages_jsonl_path),
                    "--manifest-output",
                    str(self.extraction_manifest_path),
                    "--output-dir",
                    str(self.extracted_dir),
                    "--workspace-root",
                    str(PROJECT_ROOT),
                ]
            )
            self.assertEqual(rc_extract, 0)

            rc_verify = extractor_main(
                [
                    "--verify-only",
                    "--manifest",
                    str(self.manifest_path),
                    "--pages-output",
                    str(self.pages_jsonl_path),
                    "--manifest-output",
                    str(self.extraction_manifest_path),
                    "--workspace-root",
                    str(PROJECT_ROOT),
                ]
            )
            self.assertEqual(rc_verify, 0)
