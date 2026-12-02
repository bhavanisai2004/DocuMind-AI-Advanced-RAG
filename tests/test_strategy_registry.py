"""Focused tests for M03-D strategy registry, isolation checks, and unified readiness reporting."""

from __future__ import annotations

import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app.chunking.chunk_contracts import (
    CHUNKING_ARTIFACT_VERIFIED,
    DEFAULT_CHUNKING_CONFIG_PATH,
    DEFAULT_RECURSIVE_CHUNKING_CONFIG_PATH,
    ChunkingConfigError,
    ChunkingError,
    ChunkingWriteError,
)
from app.chunking.chunking_pipeline import run_all_chunking_configurations
from app.chunking.semantic_chunker import DEFAULT_SEMANTIC_CHUNKING_CONFIG_PATH
from app.chunking.strategy_registry import (
    DEFAULT_UNIFIED_READINESS_REPORT_PATH,
    build_chunking_strategy_registry,
    generate_unified_chunking_readiness_report,
    get_strategy_entry,
    main as registry_main,
    verify_semantic_v2_synthetic_readiness,
    write_unified_chunking_readiness_report,
)
from app.ingestion.document_validator import (
    build_manifest,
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


def _build_pdf(pages: list[str]) -> bytes:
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


class TestStrategyRegistryAndM03DClosure(unittest.TestCase):
    """Tests covering strategy registry uniqueness, M03-D closure checks, and report safety."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp(prefix="_tmp_strat_reg_", dir=str(TESTS_DIR)))
        self.raw_dir = self.temp_dir / "data" / "raw"
        self.processed_dir = self.temp_dir / "data" / "processed"
        self.ext_dir = self.processed_dir / "extracted"
        self.prep_dir = self.processed_dir / "preprocessed"
        self.chunks_dir = self.processed_dir / "chunks"
        self.configs_dir = self.temp_dir / "configs"
        self.reports_dir = self.temp_dir / "reports"
        for d in (
            self.raw_dir,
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
        self.rec_cfg_path = self.configs_dir / "recursive_chunking_config.json"
        self.sem_cfg_path = self.configs_dir / "semantic_chunking_config_v2.json"
        shutil.copy2(PROJECT_ROOT / DEFAULT_CHUNKING_CONFIG_PATH, self.chunk_cfg_path)
        shutil.copy2(PROJECT_ROOT / DEFAULT_RECURSIVE_CHUNKING_CONFIG_PATH, self.rec_cfg_path)
        shutil.copy2(PROJECT_ROOT / DEFAULT_SEMANTIC_CHUNKING_CONFIG_PATH, self.sem_cfg_path)

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _populate_fixture_pipeline(self) -> None:
        long_p1 = " ".join(f"Token{i} explains attention weights." for i in range(45))
        long_p2 = "Line one details dense retrieval.\nLine two explains HNSW cosine search."
        (self.raw_dir / "sample_a.pdf").write_bytes(_build_pdf([long_p1, long_p2]))

        doc_man = build_manifest(self.raw_dir, workspace_root=PROJECT_ROOT, project_root=PROJECT_ROOT)
        write_manifest(
            doc_man,
            self.doc_manifest_path,
            approved_output_dir=self.processed_dir,
            workspace_root=PROJECT_ROOT,
            raw_dir=self.raw_dir,
        )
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
        m02 = validate_end_to_end_pipeline(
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
            m02,
            self.readiness_path,
            approved_reports_dir=self.reports_dir,
            workspace_root=PROJECT_ROOT,
        )

        common = dict(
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
        run_all_chunking_configurations(config_path=self.chunk_cfg_path, **common)
        run_all_chunking_configurations(config_path=self.rec_cfg_path, **common)

    def test_01_registry_entries_are_unique_and_complete(self) -> None:
        entries = build_chunking_strategy_registry()
        self.assertEqual(len(entries), 4)
        self.assertEqual(
            [e.configuration_id for e in entries],
            [
                "FIXED_1000_0_V1",
                "FIXED_1000_200_V1",
                "RECURSIVE_1000_200_V1",
                "SEMANTIC_1000_200_V2",
            ],
        )
        self.assertEqual(
            [e.qdrant_collection_name for e in entries],
            ["documind_fixed", "documind_overlap", "documind_recursive", "documind_semantic"],
        )
        self.assertEqual(len({e.configuration_sha256 for e in entries}), 4)
        self.assertEqual(len({e.output_subdir for e in entries}), 4)
        sem = get_strategy_entry("SEMANTIC_1000_200_V2")
        self.assertTrue(sem.requires_real_embedding_provider)
        self.assertEqual(sem.embedding_provider_status, "NOT_CONFIGURED")

    def test_02_duplicate_qdrant_collection_rejected(self) -> None:
        bad_specs = (
            {
                "configuration_id": "FIXED_1000_0_V1",
                "config_source": "chunking",
                "qdrant_collection_name": "dup_coll",
                "requires_real_embedding_provider": False,
            },
            {
                "configuration_id": "FIXED_1000_200_V1",
                "config_source": "chunking",
                "qdrant_collection_name": "dup_coll",
                "requires_real_embedding_provider": False,
            },
        )
        with self.assertRaises(ChunkingConfigError):
            build_chunking_strategy_registry(strategy_specs=bad_specs)

    def test_03_synthetic_semantic_v2_verification_helper_passes(self) -> None:
        res = verify_semantic_v2_synthetic_readiness()
        self.assertTrue(res["all_synthetic_checks_passed"])
        self.assertEqual(res["classification"], "SYNTHETIC_TEST_ONLY")
        self.assertEqual(res["configuration_id"], "SEMANTIC_1000_200_V2")
        self.assertTrue(res["guard_blocks_unapproved_real_execution"])
        self.assertTrue(res["dual_provider_distinct_chunk_ids"])
        self.assertFalse(res["whitespace_only_provider_called"])

    def test_04_unified_readiness_report_roundtrip_and_safety(self) -> None:
        self._populate_fixture_pipeline()
        report = generate_unified_chunking_readiness_report(
            chunking_config_path=self.chunk_cfg_path,
            recursive_config_path=self.rec_cfg_path,
            semantic_config_path=self.sem_cfg_path,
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
        self.assertEqual(report["verification_status"], CHUNKING_ARTIFACT_VERIFIED)
        self.assertTrue(report["readiness_gates"]["M03_D_CLOSED"])
        self.assertTrue(report["readiness_gates"]["CROSS_STRATEGY_ISOLATION_VERIFIED"])
        self.assertFalse(report["readiness_gates"]["REAL_SEMANTIC_CORPUS_CHUNKS_PRESENT"])

        out_path = self.reports_dir / "M03-D_CHUNKING_READINESS_REPORT.json"
        written = write_unified_chunking_readiness_report(
            report,
            out_path,
            approved_reports_dir=self.reports_dir,
            workspace_root=PROJECT_ROOT,
        )
        self.assertTrue(written.is_file())

        with self.assertRaises(ChunkingWriteError):
            write_unified_chunking_readiness_report(
                report,
                self.reports_dir / "M03-A_CHUNKING_COMPARISON.json",
                approved_reports_dir=self.reports_dir,
                workspace_root=PROJECT_ROOT,
            )
        with self.assertRaises(ChunkingWriteError):
            write_unified_chunking_readiness_report(
                report,
                self.configs_dir / "evil.json",
                approved_reports_dir=self.reports_dir,
                workspace_root=PROJECT_ROOT,
            )

    def test_05_tampered_collection_fails_m03d_closure(self) -> None:
        self._populate_fixture_pipeline()
        jpath = self.chunks_dir / "fixed_1000_0" / "chunks.jsonl"
        jpath.write_text('{"tampered": true}\n', encoding="utf-8")
        with self.assertRaises(ChunkingError):
            generate_unified_chunking_readiness_report(
                chunking_config_path=self.chunk_cfg_path,
                recursive_config_path=self.rec_cfg_path,
                semantic_config_path=self.sem_cfg_path,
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

    def test_06_actual_corpus_read_only_m03d_readiness(self) -> None:
        """Read-only verification that actual project corpus passes all M03-D closure checks."""
        if not (PROJECT_ROOT / "data" / "raw").exists():
            self.skipTest("Raw corpus absent.")
        exit_code = registry_main(["--verify-only"])
        self.assertEqual(exit_code, 0)
        report = generate_unified_chunking_readiness_report()
        self.assertTrue(report["readiness_gates"]["M03_D_CLOSED"])
        upstream_h = report["upstream_readiness"]
        for key in (
            "frozen_corpus_baseline_sha256",
            "document_manifest_sha256",
            "extracted_pages_jsonl_sha256",
            "extraction_manifest_sha256",
            "preprocessing_config_sha256",
            "preprocessed_pages_sha256",
            "preprocessing_manifest_sha256",
            "text_quality_report_sha256",
            "m02_readiness_report_sha256",
        ):
            self.assertIsNotNone(upstream_h.get(key), f"Expected non-null upstream hash for {key}")
        self.assertEqual(
            report["realized_collections_verification"]["cross_collection_isolation"][
                "total_realized_chunks"
            ],
            2297,
        )
        self.assertEqual(DEFAULT_UNIFIED_READINESS_REPORT_PATH.name, "M03-D_CHUNKING_READINESS_REPORT.json")


if __name__ == "__main__":
    unittest.main()
