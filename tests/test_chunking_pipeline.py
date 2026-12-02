"""End-to-end integration tests for M03-A chunking pipeline, provenance, comparison, and verification."""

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
    CHUNKING_ARTIFACT_NOT_READY,
    CHUNKING_ARTIFACT_VERIFIED,
    DEFAULT_CHUNKING_CONFIG_PATH,
    EVIDENCE_STATUS_CONSERVATIVE_COVERING,
    EVIDENCE_STATUS_EXACT_DIRECT,
    EVIDENCE_STATUS_EXACT_SHIFTED,
    ChunkingConfigError,
    ChunkingError,
    ChunkingWriteError,
    load_and_validate_chunking_config,
    resolve_safe_chunking_output_paths,
)
from app.chunking.chunking_pipeline import (
    compare_chunking_configurations,
    main as chunking_main,
    run_all_chunking_configurations,
    run_chunking_configuration,
    verify_chunking_artifacts,
)
from app.ingestion.document_validator import (
    build_manifest,
    calculate_sha256,
    create_frozen_baseline,
    write_manifest,
)
from app.ingestion.pdf_extractor import extract_corpus
from app.preprocessing.pipeline_validator import (
    READINESS_STATUS_READY,
    validate_end_to_end_pipeline,
    write_data_readiness_report,
)
from app.preprocessing.text_preprocessor import DEFAULT_CONFIG_PATH, preprocess_corpus

TESTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TESTS_DIR.parent


def _build_pdf(pages: list[str]) -> bytes:
    """Create minimal extractable PDF bytes strictly inside memory."""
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


class TestChunkingPipeline(unittest.TestCase):
    """Integration tests covering M02->M03 provenance, safety, comparison, verification, and cleanup."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp(prefix="_tmp_chunk_pipe_", dir=str(TESTS_DIR)))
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
        self.chunk_cfg_path = self.configs_dir / "chunking_config.json"
        self.comparison_path = self.reports_dir / "M03-A_CHUNKING_COMPARISON.json"

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _write_chunk_config(self, chunk_size: int = 80, overlap: int = 20) -> None:
        payload = {
            "chunking_config_version": "1.0.0",
            "chunking_schema_version": "1.0.0",
            "configurations": [
                {
                    "configuration_id": "FIXED_NO_OVERLAP_TEST",
                    "strategy": "fixed_size",
                    "chunk_size": chunk_size,
                    "chunk_overlap": 0,
                    "measurement_unit": "unicode_codepoints",
                    "cross_page_chunking": False,
                    "output_subdir": "fixed_no_overlap",
                },
                {
                    "configuration_id": "FIXED_OVERLAP_TEST",
                    "strategy": "fixed_size_overlap",
                    "chunk_size": chunk_size,
                    "chunk_overlap": overlap,
                    "measurement_unit": "unicode_codepoints",
                    "cross_page_chunking": False,
                    "output_subdir": "fixed_overlap",
                },
            ],
        }
        self.chunk_cfg_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _prepare_upstream(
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
                    r["page_status"] = (
                        "EMPTY_OR_WHITESPACE" if r["is_empty_or_whitespace"] else "EXTRACTED"
                    )
                    r["text_sha256"] = hashlib.sha256(new_t.encode("utf-8")).hexdigest()
                by_doc.setdefault(r["document_id"], []).append(r)

            with self.ext_pages_path.open("w", encoding="utf-8", newline="\n") as fh:
                for r in rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            em = json.loads(self.ext_manifest_path.read_text(encoding="utf-8"))
            em["outputs"]["pages_jsonl"]["sha256"] = calculate_sha256(self.ext_pages_path)
            em["outputs"]["pages_jsonl"]["size_bytes"] = self.ext_pages_path.stat().st_size
            em["summary"]["total_characters"] = sum(r["character_count"] for r in rows)
            em["summary"]["total_non_whitespace_characters"] = sum(
                r["non_whitespace_character_count"] for r in rows
            )
            em["summary"]["total_words"] = sum(r["word_count"] for r in rows)
            for d in em["documents"]:
                precs = by_doc[d["document_id"]]
                d["total_characters"] = sum(r["character_count"] for r in precs)
                d["total_non_whitespace_characters"] = sum(
                    r["non_whitespace_character_count"] for r in precs
                )
                d["total_words"] = sum(r["word_count"] for r in precs)
            self.ext_manifest_path.write_text(
                json.dumps(em, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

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
        self._write_chunk_config(chunk_size=chunk_size, overlap=overlap)

    def _run_both(self, *, overwrite: bool = False) -> dict[str, object]:
        return run_all_chunking_configurations(
            config_path=self.chunk_cfg_path,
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
            comparison_output_path=self.comparison_path,
            workspace_root=PROJECT_ROOT,
            overwrite=overwrite,
        )

    def test_01_valid_end_to_end_chunking_and_comparison_both_configs(self) -> None:
        self._prepare_upstream(
            {"alpha.pdf": ["Attention mechanisms improve sequence transduction quality across deep architectures. " * 3]}
        )
        out = self._run_both()
        self.assertEqual(len(out["runs"]), 2)
        self.assertTrue(self.comparison_path.is_file())
        for run in out["runs"]:
            self.assertEqual(run["readiness_status"], CHUNKING_ARTIFACT_VERIFIED)
            ver = verify_chunking_artifacts(
                run["configuration_id"],
                run["chunks_jsonl_path"],
                run["chunking_manifest_path"],
                config_path=self.chunk_cfg_path,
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
            self.assertTrue(ver["verified"], msg=ver["errors"])

    def test_02_document_and_page_identity_and_cross_page_isolation(self) -> None:
        self._prepare_upstream(
            {
                "doc_a.pdf": ["Page one alpha text only here.", "Page two alpha text stays separated."],
                "doc_b.pdf": ["Doc B distinct content body on page one."],
            },
            chunk_size=120,
            overlap=20,
        )
        out = self._run_both()
        rows = [
            json.loads(ln)
            for ln in out["runs"][0]["chunks_jsonl_path"].read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["page_number"], 1)
        self.assertEqual(rows[1]["page_number"], 2)
        self.assertEqual(rows[0]["total_document_pages"], 2)
        self.assertNotIn("Page two", rows[0]["chunk_text"])
        self.assertNotIn("Doc B", rows[1]["chunk_text"])

    def test_03_evidence_span_recovery_direct_shifted_and_conservative(self) -> None:
        # Inject long untouched prefix + Latin ligature 'ﬁ' + double space + untouched suffix
        # so chunk 0 = EXACT_DIRECT_OFFSET, middle = CONSERVATIVE_COVERING_RANGE, suffix = EXACT_SHIFTED_SPAN.
        p_text = (
            "Direct untouched prefix text longer than fifty five characters before any edits occur here. "
            + "Contains a \ufb01xed \ufb02ow ligature pair and  double space inside this middle section. "
            + "Pure unchanged trailing suffix block stays one to one here with enough characters to fill a shifted chunk."
        )
        self._prepare_upstream(
            {"lig.pdf": ["placeholder"]},
            override_ext_texts={"lig.pdf": [p_text]},
            chunk_size=55,
            overlap=15,
        )
        out = self._run_both()
        chunks = [
            json.loads(ln)
            for ln in out["runs"][0]["chunks_jsonl_path"].read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        statuses = [c["evidence_mapping_status"] for c in chunks]
        self.assertIn(EVIDENCE_STATUS_EXACT_DIRECT, statuses)
        self.assertIn(EVIDENCE_STATUS_CONSERVATIVE_COVERING, statuses)
        self.assertIn(EVIDENCE_STATUS_EXACT_SHIFTED, statuses)
        self.assertEqual(chunks[0]["original_start_offset"], chunks[0]["cleaned_start_offset"])

    def test_04_quality_warning_propagation_and_empty_page_accounting(self) -> None:
        warn_text = "Math vector glyph \uf8ee and control \u0017 preserved cleanly for warning propagation."
        self._prepare_upstream(
            {"warn_empty.pdf": ["placeholder", ""]},
            override_ext_texts={"warn_empty.pdf": [warn_text, ""]},
            chunk_size=40,
            overlap=10,
        )
        out = self._run_both()
        for run in out["runs"]:
            man = run["manifest"]
            self.assertEqual(man["processed_counts"]["page_count"], 2)
            self.assertEqual(man["processed_counts"]["chunked_page_count"], 1)
            self.assertEqual(man["processed_counts"]["empty_source_pages_count"], 1)
            self.assertEqual(len(man["empty_source_page_ids"]), 1)
            # Both page 1 (math/control warning) and page 2 (empty page warning) carry warnings in manifest,
            # while only nonempty page 1 emits chunk records carrying inherited warnings forward.
            self.assertEqual(man["inherited_warning_summary"]["pages_with_inherited_warnings_count"], 2)
            chunks = [
                json.loads(ln)
                for ln in run["chunks_jsonl_path"].read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertGreaterEqual(len(chunks), 2)
            for ch in chunks:
                self.assertTrue(ch["has_inherited_quality_warnings"])
                self.assertGreaterEqual(len(ch["quality_warnings"]), 2)

    def test_05_input_artifact_hash_mismatch_rejection(self) -> None:
        self._prepare_upstream({"hash_test.pdf": ["Simple document content for hash mismatch check."]})
        # Alter preprocessed_pages.jsonl after M02 readiness report
        self.prep_pages_path.write_text(
            self.prep_pages_path.read_text(encoding="utf-8") + " ",
            encoding="utf-8",
        )
        with self.assertRaises(ChunkingError):
            self._run_both()

    def test_06_chunking_config_mismatch_and_invalid_strategy_rejected(self) -> None:
        self._prepare_upstream({"cfg_bad.pdf": ["Configuration test text."]})
        bad_cfg = self.configs_dir / "bad_chunking_config.json"
        bad_cfg.write_text(
            json.dumps(
                {
                    "chunking_config_version": "1.0.0",
                    "chunking_schema_version": "1.0.0",
                    "configurations": [
                        {
                            "configuration_id": "BAD_STRAT",
                            "strategy": "recursive",
                            "chunk_size": 100,
                            "chunk_overlap": 0,
                            "measurement_unit": "unicode_codepoints",
                            "cross_page_chunking": False,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        with self.assertRaises(ChunkingConfigError):
            load_and_validate_chunking_config(bad_cfg, workspace_root=PROJECT_ROOT)

    def test_07_unsafe_output_path_and_unrelated_file_protection(self) -> None:
        unrelated = self.chunks_dir / "unrelated_file.json"
        unrelated.write_text('{"unrelated": true}\n', encoding="utf-8")

        with self.assertRaises(ChunkingWriteError):
            resolve_safe_chunking_output_paths(
                self.raw_dir / "chunks.jsonl",
                self.chunks_dir / "manifest.json",
                approved_chunks_dir=self.chunks_dir,
                raw_dir=self.raw_dir,
                extracted_dir=self.ext_dir,
                preprocessed_dir=self.prep_dir,
                workspace_root=PROJECT_ROOT,
            )
        with self.assertRaises(ChunkingWriteError):
            resolve_safe_chunking_output_paths(
                self.chunks_dir / "chunks.jsonl",
                unrelated,
                approved_chunks_dir=self.chunks_dir,
                raw_dir=self.raw_dir,
                extracted_dir=self.ext_dir,
                preprocessed_dir=self.prep_dir,
                workspace_root=PROJECT_ROOT,
                overwrite=True,
            )
        with patch("app.chunking.chunk_contracts._is_link_or_reparse_point", return_value=True):
            with self.assertRaises(ChunkingWriteError):
                resolve_safe_chunking_output_paths(
                    self.chunks_dir / "chunks.jsonl",
                    self.chunks_dir / "chunking_manifest.json",
                    approved_chunks_dir=self.chunks_dir,
                    raw_dir=self.raw_dir,
                    extracted_dir=self.ext_dir,
                    preprocessed_dir=self.prep_dir,
                    workspace_root=PROJECT_ROOT,
                )

    def test_08_duplicate_chunk_id_detection(self) -> None:
        self._prepare_upstream({"dup.pdf": ["Short deterministic text for duplication test."]})
        out = self._run_both()
        r0 = out["runs"][0]
        jpath = r0["chunks_jsonl_path"]
        lines = jpath.read_text(encoding="utf-8").splitlines()
        jpath.write_text("\n".join([lines[0], lines[0]]) + "\n", encoding="utf-8")

        ver = verify_chunking_artifacts(
            r0["configuration_id"],
            jpath,
            r0["chunking_manifest_path"],
            config_path=self.chunk_cfg_path,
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

    def test_09_missing_or_modified_output_artifact_detection(self) -> None:
        self._prepare_upstream({"mod.pdf": ["Content verifying modified manifest or missing JSONL is caught."]})
        out = self._run_both()
        r0 = out["runs"][0]
        man = json.loads(r0["chunking_manifest_path"].read_text(encoding="utf-8"))
        man["processed_counts"]["chunk_count"] = 999
        r0["chunking_manifest_path"].write_text(json.dumps(man, indent=2), encoding="utf-8")

        ver_mod = verify_chunking_artifacts(
            r0["configuration_id"],
            r0["chunks_jsonl_path"],
            r0["chunking_manifest_path"],
            config_path=self.chunk_cfg_path,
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
        self.assertFalse(ver_mod["verified"])

        r0["chunks_jsonl_path"].unlink()
        ver_miss = verify_chunking_artifacts(
            r0["configuration_id"],
            r0["chunks_jsonl_path"],
            r0["chunking_manifest_path"],
            config_path=self.chunk_cfg_path,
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
        self.assertFalse(ver_miss["verified"])

    def test_10_structural_comparison_metrics_and_overlap_isolation(self) -> None:
        # Two short unrelated pages sharing identical words must show ZERO repeated overlap chars in fixed_size!
        repeated_phrase = "common words across unrelated pages stay non duplicated "
        doc2_text = (repeated_phrase + " ".join(["token"] * 25))[:150]
        self._prepare_upstream(
            {
                "cmp_1.pdf": [repeated_phrase + "ending."],
                "cmp_2.pdf": [doc2_text],
            },
            chunk_size=80,
            overlap=20,
        )
        out = self._run_both()
        cmp_rep = out["comparison"]
        m_no_ov = cmp_rep["structural_metrics_by_configuration"]["FIXED_NO_OVERLAP_TEST"]
        m_ov = cmp_rep["structural_metrics_by_configuration"]["FIXED_OVERLAP_TEST"]
        self.assertEqual(m_no_ov["repeated_source_character_coverage"], 0)
        self.assertEqual(m_no_ov["overlap_duplication_ratio"], 0.0)
        self.assertEqual(m_no_ov["unique_source_character_coverage"], m_ov["unique_source_character_coverage"])
        self.assertEqual(m_ov["repeated_source_character_coverage"], 40)
        self.assertGreater(cmp_rep["deltas_overlap_minus_baseline"]["chunk_count_delta"], 0)

    def test_11_failed_artifact_publication_cleanup(self) -> None:
        self._prepare_upstream({"fail_pub.pdf": ["Text before simulated manifest write error."]})
        with patch("app.chunking.chunking_pipeline._atomic_write_json", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                run_chunking_configuration(
                    "FIXED_NO_OVERLAP_TEST",
                    config_path=self.chunk_cfg_path,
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
        leftovers = list(self.chunks_dir.rglob("*"))
        self.assertFalse(any(p.is_file() for p in leftovers), msg=leftovers)

    def test_12_upstream_artifacts_strictly_untouched(self) -> None:
        self._prepare_upstream({"immut.pdf": ["Upstream immutability verification string."]})
        before_hashes = {
            str(p): calculate_sha256(p)
            for p in (
                self.doc_manifest_path,
                self.baseline_path,
                self.ext_pages_path,
                self.ext_manifest_path,
                self.prep_pages_path,
                self.prep_manifest_path,
                self.qreport_path,
                self.readiness_path,
            )
        }
        self._run_both()
        after_hashes = {p: calculate_sha256(Path(p)) for p in before_hashes}
        self.assertEqual(before_hashes, after_hashes)

    def test_13_cli_run_and_verify_only_roundtrip(self) -> None:
        self._prepare_upstream({"cli.pdf": ["CLI test content spanning well beyond eighty Unicode characters for two chunks."]})
        common_args = [
            "--config", str(self.chunk_cfg_path),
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
            "--comparison-output", str(self.comparison_path),
        ]
        with patch("sys.stdout", new_callable=io.StringIO) as out1:
            rc1 = chunking_main(common_args)
        self.assertEqual(rc1, 0, msg=out1.getvalue())

        with patch("sys.stdout", new_callable=io.StringIO) as out2:
            rc2 = chunking_main(common_args + ["--verify-only"])
        self.assertEqual(rc2, 0, msg=out2.getvalue())
        self.assertTrue(json.loads(out2.getvalue())["verified"])

    def test_14_actual_config_loads_and_validates_strictly(self) -> None:
        bundle, cfg_sha, _ = load_and_validate_chunking_config(
            PROJECT_ROOT / DEFAULT_CHUNKING_CONFIG_PATH,
            workspace_root=PROJECT_ROOT,
        )
        self.assertEqual(bundle["chunking_schema_version"], "1.0.0")
        self.assertEqual(len(cfg_sha), 64)
        self.assertEqual(
            [c["configuration_id"] for c in bundle["configurations"]],
            ["FIXED_1000_0_V1", "FIXED_1000_200_V1"],
        )
