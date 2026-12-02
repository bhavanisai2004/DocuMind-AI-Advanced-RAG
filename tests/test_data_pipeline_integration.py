"""End-to-end synthetic & real-corpus integration tests for DocuMind AI M02-D."""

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

from app.ingestion.document_validator import (
    build_manifest,
    calculate_sha256,
    write_manifest,
)
from app.ingestion.pdf_extractor import extract_corpus
from app.preprocessing.pipeline_validator import (
    DEFAULT_DATA_READINESS_REPORT_PATH,
    PipelineValidationError,
    READINESS_STATUS_NOT_READY,
    READINESS_STATUS_READY,
    main as pipeline_main,
    validate_end_to_end_pipeline,
    verify_representative_evidence_recovery,
    write_data_readiness_report,
)
from app.preprocessing.text_preprocessor import (
    DEFAULT_CONFIG_PATH,
    preprocess_corpus,
)

TESTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TESTS_DIR.parent


def _build_pdf(pages: list[str]) -> bytes:
    """Build valid extractable PDF bytes cleanly in memory using ``pypdf``."""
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


class TestDataPipelineIntegration(unittest.TestCase):
    """Comprehensive M02-D end-to-end data pipeline integration test suite."""

    def setUp(self) -> None:
        self.temp_dir = Path(
            tempfile.mkdtemp(prefix="_tmp_pipeline_int_", dir=str(TESTS_DIR))
        )
        self.raw_dir = self.temp_dir / "raw"
        self.processed_dir = self.temp_dir / "processed"
        self.extracted_dir = self.processed_dir / "extracted"
        self.prep_dir = self.processed_dir / "preprocessed"
        self.configs_dir = self.temp_dir / "configs"
        self.reports_dir = self.temp_dir / "reports"
        for d in (
            self.raw_dir,
            self.processed_dir,
            self.extracted_dir,
            self.prep_dir,
            self.configs_dir,
            self.reports_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

        self.config_path = self.configs_dir / "preprocessing_config.json"
        shutil.copy2(PROJECT_ROOT / DEFAULT_CONFIG_PATH, self.config_path)

        self.doc_manifest_path = self.processed_dir / "document_manifest.json"
        self.ext_pages_path = self.extracted_dir / "extracted_pages.jsonl"
        self.ext_manifest_path = self.extracted_dir / "extraction_manifest.json"
        self.prep_pages_path = self.prep_dir / "preprocessed_pages.jsonl"
        self.prep_manifest_path = self.prep_dir / "preprocessing_manifest.json"
        self.qreport_path = self.prep_dir / "text_quality_report.json"
        self.readiness_report_path = self.reports_dir / "M02_DATA_READINESS_REPORT.json"

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _run_full_synthetic_pipeline(
        self,
        pdf_specs: dict[str, list[str]],
        *,
        override_extracted_texts: dict[str, list[str]] | None = None,
    ) -> dict:
        """Create synthetic PDFs and run M01 -> M02-B -> M02-C inside temp_dir."""
        for fname, page_list in pdf_specs.items():
            (self.raw_dir / fname).write_bytes(_build_pdf(page_list))

        manifest = build_manifest(self.raw_dir, workspace_root=PROJECT_ROOT)
        write_manifest(
            manifest,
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

        if override_extracted_texts is not None:
            # Inject UTF-8 Unicode/PUA/control strings consistently into M02-B artifacts before M02-C.
            recs = [
                json.loads(line)
                for line in self.ext_pages_path.read_text(encoding="utf-8").splitlines()
            ]
            by_doc: dict[str, list[dict]] = {}
            for r in recs:
                fn = r["source_filename"]
                pidx = r["page_number"] - 1
                if fn in override_extracted_texts and pidx < len(override_extracted_texts[fn]):
                    t = override_extracted_texts[fn][pidx]
                    r["text"] = t
                    r["character_count"] = len(t)
                    r["non_whitespace_character_count"] = sum(1 for c in t if not c.isspace())
                    r["word_count"] = len(t.split())
                    r["is_empty_or_whitespace"] = r["non_whitespace_character_count"] == 0
                    r["page_status"] = (
                        "EMPTY_OR_WHITESPACE" if r["is_empty_or_whitespace"] else "EXTRACTED"
                    )
                    r["text_sha256"] = hashlib.sha256(t.encode("utf-8")).hexdigest()
                by_doc.setdefault(r["document_id"], []).append(r)

            raw_jsonl = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)
            self.ext_pages_path.write_bytes(raw_jsonl.encode("utf-8"))

            em = json.loads(self.ext_manifest_path.read_text(encoding="utf-8"))
            em["outputs"]["pages_jsonl"]["size_bytes"] = self.ext_pages_path.stat().st_size
            em["outputs"]["pages_jsonl"]["sha256"] = calculate_sha256(self.ext_pages_path)
            em["summary"]["total_characters"] = sum(r["character_count"] for r in recs)
            em["summary"]["total_non_whitespace_characters"] = sum(
                r["non_whitespace_character_count"] for r in recs
            )
            em["summary"]["total_words"] = sum(r["word_count"] for r in recs)
            for d in em["documents"]:
                precs = by_doc[d["document_id"]]
                d["total_characters"] = sum(r["character_count"] for r in precs)
                d["total_non_whitespace_characters"] = sum(
                    r["non_whitespace_character_count"] for r in precs
                )
                d["total_words"] = sum(r["word_count"] for r in precs)
            self.ext_manifest_path.write_text(json.dumps(em, indent=2, ensure_ascii=False), encoding="utf-8")

        return preprocess_corpus(
            config_path=self.config_path,
            extracted_pages_path=self.ext_pages_path,
            extraction_manifest_path=self.ext_manifest_path,
            document_manifest_path=self.doc_manifest_path,
            baseline_path=None,
            preprocessed_pages_path=self.prep_pages_path,
            preprocessing_manifest_path=self.prep_manifest_path,
            quality_report_path=self.qreport_path,
            approved_output_dir=self.prep_dir,
            raw_dir=self.raw_dir,
            extracted_dir=self.extracted_dir,
            workspace_root=PROJECT_ROOT,
        )

    def _validate_temp_pipeline(self) -> dict:
        return validate_end_to_end_pipeline(
            raw_dir=self.raw_dir,
            document_manifest_path=self.doc_manifest_path,
            baseline_path=None,
            extracted_pages_path=self.ext_pages_path,
            extraction_manifest_path=self.ext_manifest_path,
            config_path=self.config_path,
            preprocessed_pages_path=self.prep_pages_path,
            preprocessing_manifest_path=self.prep_manifest_path,
            quality_report_path=self.qreport_path,
            workspace_root=PROJECT_ROOT,
        )

    def test_01_valid_synthetic_pdf_to_cleaned_text_pipeline(self) -> None:
        self._run_full_synthetic_pipeline({"doc1.pdf": ["Valid single document pipeline check."]})
        report = self._validate_temp_pipeline()
        self.assertTrue(report["chunking_ready"])
        self.assertEqual(report["readiness_status"], READINESS_STATUS_READY)
        self.assertEqual(report["counts"]["raw_pdf_count"], 1)
        self.assertEqual(report["counts"]["preprocessed_page_count"], 1)

    def test_02_multiple_document_processing(self) -> None:
        self._run_full_synthetic_pipeline(
            {
                "alpha.pdf": ["Alpha research text."],
                "beta.pdf": ["Beta survey passage."],
                "gamma.pdf": ["Gamma glossary item."],
            }
        )
        report = self._validate_temp_pipeline()
        self.assertTrue(report["chunking_ready"])
        self.assertEqual(report["counts"]["raw_pdf_count"], 3)
        self.assertEqual(report["counts"]["preprocessed_document_count"], 3)
        self.assertEqual(report["counts"]["preprocessed_page_count"], 3)

    def test_03_multiple_page_identity_preservation(self) -> None:
        self._run_full_synthetic_pipeline(
            {"multi.pdf": ["Page one text.", "Page two text.", "Page three text.", "Page four text."]}
        )
        report = self._validate_temp_pipeline()
        self.assertTrue(report["chunking_ready"])
        records = [json.loads(l) for l in self.prep_pages_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([r["page_number"] for r in records], [1, 2, 3, 4])
        self.assertTrue(all(r["page_id"].endswith(f"_p000{r['page_number']}") for r in records))

    def test_04_source_pdf_modification_detection(self) -> None:
        self._run_full_synthetic_pipeline({"immutable.pdf": ["Original bytes"]})
        (self.raw_dir / "immutable.pdf").write_bytes(_build_pdf(["Tampered bytes!"]))
        report = self._validate_temp_pipeline()
        self.assertFalse(report["chunking_ready"])
        self.assertEqual(report["readiness_status"], READINESS_STATUS_NOT_READY)
        self.assertFalse(report["integration_validation_results"]["raw_to_document_manifest_passed"])

    def test_05_document_manifest_mismatch_detection(self) -> None:
        self._run_full_synthetic_pipeline({"doc.pdf": ["Clean"]})
        dm = json.loads(self.doc_manifest_path.read_text(encoding="utf-8"))
        dm["documents"][0]["sha256"] = "0" * 64
        self.doc_manifest_path.write_text(json.dumps(dm, indent=2), encoding="utf-8")
        report = self._validate_temp_pipeline()
        self.assertFalse(report["chunking_ready"])

    def test_06_missing_extracted_page_detection(self) -> None:
        self._run_full_synthetic_pipeline({"two_pages.pdf": ["Page 1", "Page 2"]})
        ext_lines = self.ext_pages_path.read_text(encoding="utf-8").splitlines()
        # Keep only page 1 and re-seal M02-B jsonl hash? Even simpler: deleting line 2 fails M02-B & M02-C reconciliation!
        self.ext_pages_path.write_text(ext_lines[0] + "\n", encoding="utf-8")
        report = self._validate_temp_pipeline()
        self.assertFalse(report["chunking_ready"])

    def test_07_duplicate_page_id_detection(self) -> None:
        self._run_full_synthetic_pipeline({"dup.pdf": ["Only page"]})
        prep_lines = self.prep_pages_path.read_text(encoding="utf-8").splitlines()
        self.prep_pages_path.write_text(prep_lines[0] + "\n" + prep_lines[0] + "\n", encoding="utf-8")
        report = self._validate_temp_pipeline()
        self.assertFalse(report["chunking_ready"])
        self.assertIn("duplicate page_id", " ".join(report["integration_validation_results"]["errors"]).lower())

    def test_08_incorrect_physical_page_numbering_detection(self) -> None:
        self._run_full_synthetic_pipeline({"pnum.pdf": ["One", "Two"]})
        recs = [json.loads(l) for l in self.prep_pages_path.read_text(encoding="utf-8").splitlines()]
        recs[1]["page_number"] = 99
        self.prep_pages_path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs),
            encoding="utf-8",
        )
        report = self._validate_temp_pipeline()
        self.assertFalse(report["chunking_ready"])

    def test_09_changed_original_extracted_text_detection(self) -> None:
        self._run_full_synthetic_pipeline({"orig_tamper.pdf": ["Original exact sentence"]})
        recs = [json.loads(l) for l in self.ext_pages_path.read_text(encoding="utf-8").splitlines()]
        recs[0]["text"] = "Modified raw sentence!!"
        self.ext_pages_path.write_text(json.dumps(recs[0], ensure_ascii=False) + "\n", encoding="utf-8")
        report = self._validate_temp_pipeline()
        self.assertFalse(report["chunking_ready"])

    def test_10_changed_cleaned_text_detection(self) -> None:
        self._run_full_synthetic_pipeline({"clean_tamper.pdf": ["Hello world sentence"]})
        recs = [json.loads(l) for l in self.prep_pages_path.read_text(encoding="utf-8").splitlines()]
        recs[0]["cleaned_text"] = "Hello OTHER sentence"
        self.prep_pages_path.write_text(json.dumps(recs[0], ensure_ascii=False) + "\n", encoding="utf-8")
        report = self._validate_temp_pipeline()
        self.assertFalse(report["chunking_ready"])

    def test_11_invalid_offset_mapping_detection(self) -> None:
        self._run_full_synthetic_pipeline({"badmap.pdf": ["Map integrity check"]})
        recs = [json.loads(l) for l in self.prep_pages_path.read_text(encoding="utf-8").splitlines()]
        recs[0]["span_mapping"]["segments"][0][1] = 999
        self.prep_pages_path.write_text(json.dumps(recs[0], ensure_ascii=False) + "\n", encoding="utf-8")
        report = self._validate_temp_pipeline()
        self.assertFalse(report["chunking_ready"])

    def test_12_evidence_recovery_after_multiple_transformations(self) -> None:
        rich_text = (
            "Page Summary \ue5cf\r\n"
            "e\u0301valuation   of bene\ufb01ts\u00a0and \ufb02ow\r\n"
            "Attention(Q, K, V ) with \u03b1 + \uf8ee 1 \uf8f9 and Gold 7 \x13 51.1"
        )
        self._run_full_synthetic_pipeline(
            {"rich.pdf": ["placeholder"]},
            override_extracted_texts={"rich.pdf": [rich_text]},
        )
        report = self._validate_temp_pipeline()
        self.assertTrue(report["chunking_ready"])
        cats = report["evidence_mapping_validation"]["category_verified_counts"]
        self.assertGreater(cats["unicode_composition"], 0)
        self.assertGreater(cats["ligature_expansion"], 0)
        self.assertGreater(cats["nbsp_replacement"], 0)
        self.assertGreater(cats["whitespace_collapse"], 0)
        self.assertGreater(cats["ui_icon_removal"], 0)
        self.assertGreater(cats["preserved_math_or_control"], 0)

    def test_13_preprocessing_configuration_mismatch_detection(self) -> None:
        self._run_full_synthetic_pipeline({"cfg.pdf": ["Config mismatch check"]})
        self.config_path.write_text(self.config_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        report = self._validate_temp_pipeline()
        self.assertFalse(report["chunking_ready"])

    def test_14_unresolved_warning_preservation_and_drop_detection(self) -> None:
        warn_text = "Table 3 row \x13 51.1 and bracket \uf8ee x \uf8f9"
        self._run_full_synthetic_pipeline(
            {"warn.pdf": ["placeholder"]},
            override_extracted_texts={"warn.pdf": [warn_text]},
        )
        report_ok = self._validate_temp_pipeline()
        self.assertTrue(report_ok["chunking_ready"])
        self.assertEqual(report_ok["counts"]["pages_with_quality_warnings_count"], 1)
        self.assertEqual(report_ok["counts"]["unresolved_quality_warnings_count"], 2)

        # Silently remove unresolved warnings from text_quality_report.json -> must FAIL validation!
        qr = json.loads(self.qreport_path.read_text(encoding="utf-8"))
        qr["unresolved_quality_warnings"] = []
        qr["unresolved_quality_warnings_count"] = 0
        self.qreport_path.write_text(json.dumps(qr, indent=2), encoding="utf-8")
        report_bad = self._validate_temp_pipeline()
        self.assertFalse(report_bad["chunking_ready"])

    def test_15_stale_and_incomplete_artifact_rejection(self) -> None:
        self._run_full_synthetic_pipeline({"stale.pdf": ["Fresh text"]})
        self.qreport_path.unlink()
        report = self._validate_temp_pipeline()
        self.assertFalse(report["chunking_ready"])

    def test_16_unsafe_output_path_handling(self) -> None:
        self._run_full_synthetic_pipeline({"safe_out.pdf": ["Safe report check"]})
        report = self._validate_temp_pipeline()

        unrelated = self.reports_dir / "unrelated_notes.json"
        unrelated.write_text('{"other": true}\n', encoding="utf-8")

        with self.assertRaises(PipelineValidationError):
            write_data_readiness_report(
                report,
                self.raw_dir / "M02_DATA_READINESS_REPORT.json",
                approved_reports_dir=self.reports_dir,
                workspace_root=PROJECT_ROOT,
            )
        with self.assertRaises(PipelineValidationError):
            write_data_readiness_report(
                report,
                unrelated,
                approved_reports_dir=self.reports_dir,
                workspace_root=PROJECT_ROOT,
                overwrite=True,
            )
        with patch("app.preprocessing.pipeline_validator._is_link_or_reparse_point", return_value=True):
            with self.assertRaises(PipelineValidationError):
                write_data_readiness_report(
                    report,
                    self.readiness_report_path,
                    approved_reports_dir=self.reports_dir,
                    workspace_root=PROJECT_ROOT,
                )

        written = write_data_readiness_report(
            report,
            self.readiness_report_path,
            approved_reports_dir=self.reports_dir,
            workspace_root=PROJECT_ROOT,
        )
        self.assertTrue(written.is_file())

    def test_17_failed_readiness_gate_prevents_publishing_ready_status(self) -> None:
        self._run_full_synthetic_pipeline({"gate.pdf": ["Gate check"]})
        (self.raw_dir / "gate.pdf").unlink()
        failed_report = self._validate_temp_pipeline()
        self.assertFalse(failed_report["chunking_ready"])

        with self.assertRaises(PipelineValidationError):
            write_data_readiness_report(
                failed_report,
                self.readiness_report_path,
                approved_reports_dir=self.reports_dir,
                workspace_root=PROJECT_ROOT,
                allow_not_ready=False,
            )

        with patch("sys.stdout", new_callable=io.StringIO), patch("sys.stderr", new_callable=io.StringIO):
            rc = pipeline_main(
                [
                    "--raw-dir", str(self.raw_dir),
                    "--document-manifest", str(self.doc_manifest_path),
                    "--no-baseline",
                    "--extracted-pages", str(self.ext_pages_path),
                    "--extraction-manifest", str(self.ext_manifest_path),
                    "--config", str(self.config_path),
                    "--preprocessed-pages", str(self.prep_pages_path),
                    "--preprocessing-manifest", str(self.prep_manifest_path),
                    "--quality-report", str(self.qreport_path),
                    "--workspace-root", str(PROJECT_ROOT),
                ]
            )
            self.assertEqual(rc, 1)

    def test_18_deterministic_end_to_end_repeatability(self) -> None:
        self._run_full_synthetic_pipeline({"rep.pdf": ["Repeated determinism check"]})
        run1_lines = self.prep_pages_path.read_text(encoding="utf-8")

        shutil.rmtree(self.processed_dir)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.extracted_dir.mkdir(parents=True, exist_ok=True)
        self.prep_dir.mkdir(parents=True, exist_ok=True)
        self._run_full_synthetic_pipeline({"rep.pdf": ["Repeated determinism check"]})
        run2_lines = self.prep_pages_path.read_text(encoding="utf-8")

        self.assertEqual(run1_lines, run2_lines)

    def test_19_actual_corpus_read_only_validation_and_evidence_recovery(self) -> None:
        """Read-only verification that the frozen 10-PDF actual corpus passes full integration validation."""
        report = validate_end_to_end_pipeline(workspace_root=PROJECT_ROOT)
        self.assertTrue(report["chunking_ready"])
        self.assertEqual(report["readiness_status"], READINESS_STATUS_READY)
        self.assertEqual(report["counts"]["raw_pdf_count"], 10)
        self.assertEqual(report["counts"]["extracted_page_count"], 224)
        self.assertEqual(report["counts"]["preprocessed_page_count"], 224)
        self.assertEqual(report["counts"]["pages_with_quality_warnings_count"], 5)
        self.assertEqual(report["counts"]["unresolved_quality_warnings_count"], 5)
        ev = verify_representative_evidence_recovery(workspace_root=PROJECT_ROOT)
        self.assertTrue(ev["passed"])
        self.assertEqual(ev["documents_covered"], 10)
