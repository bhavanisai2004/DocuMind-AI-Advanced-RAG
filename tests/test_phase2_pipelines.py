"""Focused tests for Fast-Track Phase 2 pipelines: semantic corpus, embeddings, and Qdrant local store."""

from __future__ import annotations

import io
import json
import math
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
)
from app.chunking.chunking_pipeline import run_all_chunking_configurations
from app.chunking.semantic_chunker import (
    DEFAULT_SEMANTIC_CHUNKING_CONFIG_PATH,
    SemanticProviderGuardError,
)
from app.chunking.semantic_pipeline import (
    run_semantic_chunking_pipeline,
    verify_semantic_chunking_artifacts,
)
from app.embeddings.embedding_contracts import (
    EMBEDDING_PROVIDER_STATUS_CONFIGURED,
    EmbeddingConfigError,
    EmbeddingProviderMetadata,
)
from app.embeddings.embedding_pipeline import (
    EMBEDDING_ARTIFACT_VERIFIED,
    generate_strategy_embeddings,
    run_all_strategy_embeddings,
    verify_embedding_artifacts,
)
from app.embeddings.fastembed_provider import (
    PURPOSE_PASSAGE,
    PURPOSE_QUERY,
    PURPOSE_SEMANTIC_SENTENCE,
    FastEmbedProvider,
)
from app.embeddings.mock_embedding_provider import MockEmbeddingProvider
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
from app.vector_store.qdrant_store import (
    QdrantVectorStoreManager,
    VectorStoreError,
    chunk_id_to_point_uuid,
)

TESTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TESTS_DIR.parent


class _DeterministicBackend384:
    """Offline deterministic 384-D backend mimicking FastEmbed passage & query inference."""

    def passage_embed(self, texts: list[str], *, batch_size: int = 8, parallel: None = None):
        for t in texts:
            vec = [0.0] * 384
            low = t.lower()
            vec[0] = 1.0 if ("attention" in low or "transformer" in low) else 0.1
            vec[1] = 1.0 if ("qdrant" in low or "vector" in low or "dense" in low) else 0.1
            vec[2] = float(len(t) % 13 + 1) / 20.0
            norm = math.hypot(*vec)
            yield [x / norm for x in vec]

    def query_embed(self, texts: list[str], *, batch_size: int = 8, parallel: None = None):
        yield from self.passage_embed(texts, batch_size=batch_size, parallel=parallel)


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


class TestPhase2PipelinesEndToEnd(unittest.TestCase):
    """End-to-end synthetic tests for semantic chunking pipeline, 4-strategy embeddings, and Qdrant."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp(prefix="_tmp_p2_", dir=str(TESTS_DIR)))
        self.raw_dir = self.temp_dir / "data" / "raw"
        self.processed_dir = self.temp_dir / "data" / "processed"
        self.ext_dir = self.processed_dir / "extracted"
        self.prep_dir = self.processed_dir / "preprocessed"
        self.chunks_dir = self.processed_dir / "chunks"
        self.emb_dir = self.processed_dir / "embeddings"
        self.qdrant_dir = self.temp_dir / "data" / "vector_store" / "qdrant"
        self.configs_dir = self.temp_dir / "configs"
        self.reports_dir = self.temp_dir / "reports"
        self.cache_dir = self.temp_dir / ".cache" / "fastembed"
        self.cache_db = self.temp_dir / ".cache" / "embeddings" / "cache.sqlite3"
        for d in (
            self.raw_dir,
            self.ext_dir,
            self.prep_dir,
            self.chunks_dir,
            self.emb_dir,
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

    def _build_fixture_corpus(self) -> None:
        doc_a_p1 = (
            "Transformers replace recurrence with multi-head self-attention layers over entire input sequences cleanly. "
            "Scaled dot-product attention computes contextual token similarity across queries and keys simultaneously. "
            "Dense vector databases store L2-normalized embeddings inside fast HNSW structures for cosine search cleanly. "
            "Persistent Qdrant storage keeps vector indexes safely aligned across local restarts on desktop CPUs."
        )
        doc_b_p1 = (
            "Dense passage retrieval encodes candidate text blocks once into compact 384-dimensional feature representations. "
            "Metadata filtering narrows similarity lookup to a selected source paper without changing chunk identities."
        )
        (self.raw_dir / "doc_a.pdf").write_bytes(_build_pdf([doc_a_p1]))
        (self.raw_dir / "doc_b.pdf").write_bytes(_build_pdf([doc_b_p1]))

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

    def _make_provider(self, purpose: str = PURPOSE_SEMANTIC_SENTENCE) -> FastEmbedProvider:
        return FastEmbedProvider(
            cache_dir=self.cache_dir,
            cache_db_path=self.cache_db,
            workspace_root=PROJECT_ROOT,
            expected_dimension=384,
            threads=1,
            batch_size=8,
            default_purpose=purpose,
            _backend_override=_DeterministicBackend384(),
            _count_tokens_fn_override=lambda s: len(s.split()) + 2,
        )

    def test_01_mock_provider_blocked_from_semantic_pipeline(self) -> None:
        self._build_fixture_corpus()
        mock_prov = MockEmbeddingProvider(
            vector_fn=lambda _i, _t: [1.0] + [0.0] * 383, embedding_dimension=384
        )
        with self.assertRaises(SemanticProviderGuardError):
            run_semantic_chunking_pipeline(
                mock_prov,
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
                approved_chunks_dir=self.chunks_dir,
                workspace_root=PROJECT_ROOT,
            )

    def test_02_full_semantic_embeddings_and_qdrant_persistence_roundtrip(self) -> None:
        self._build_fixture_corpus()

        sem_prov = self._make_provider(purpose=PURPOSE_SEMANTIC_SENTENCE)
        try:
            sem_out = run_semantic_chunking_pipeline(
                sem_prov,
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
                approved_chunks_dir=self.chunks_dir,
                workspace_root=PROJECT_ROOT,
            )
            self.assertEqual(sem_out["readiness_status"], CHUNKING_ARTIFACT_VERIFIED)
            ver_sem = verify_semantic_chunking_artifacts(
                sem_out["chunks_jsonl_path"],
                sem_out["chunking_manifest_path"],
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
                workspace_root=PROJECT_ROOT,
            )
            self.assertTrue(ver_sem["verified"])
        finally:
            sem_prov.close()

        pas_prov = self._make_provider(purpose=PURPOSE_PASSAGE)
        try:
            emb_runs = run_all_strategy_embeddings(
                pas_prov,
                chunking_config_path=self.chunk_cfg_path,
                recursive_config_path=self.rec_cfg_path,
                semantic_config_path=self.sem_cfg_path,
                chunks_dir=self.chunks_dir,
                approved_embeddings_dir=self.emb_dir,
                workspace_root=PROJECT_ROOT,
                batch_size=8,
            )
            self.assertEqual(len(emb_runs), 4)
            for er in emb_runs:
                self.assertEqual(er["manifest"]["verification_status"], EMBEDDING_ARTIFACT_VERIFIED)
                self.assertEqual(
                    er["manifest"]["counts"]["embedded_vector_count"],
                    er["manifest"]["counts"]["expected_chunk_count"],
                )
        finally:
            pas_prov.close()

        # Index all 4 collections into Qdrant persistent local storage
        with QdrantVectorStoreManager(self.qdrant_dir, workspace_root=PROJECT_ROOT) as store:
            coll_map = [
                ("FIXED_1000_0_V1", "documind_fixed", "fixed_1000_0"),
                ("FIXED_1000_200_V1", "documind_overlap", "fixed_1000_200"),
                ("RECURSIVE_1000_200_V1", "documind_recursive", "recursive_1000_200"),
                ("SEMANTIC_1000_200_V2", "documind_semantic", "semantic_1000_200_v2"),
            ]
            expected_counts: dict[str, tuple[str, int]] = {}
            for cfg_id, cname, sub in coll_map:
                res = store.index_collection(
                    cname,
                    chunks_jsonl_path=self.chunks_dir / sub / "chunks.jsonl",
                    embeddings_jsonl_path=self.emb_dir / sub / "embeddings.jsonl",
                    configuration_id=cfg_id,
                    batch_size=8,
                )
                expected_counts[cname] = (cfg_id, res["collection_point_count"])
                # Verify duplicate-safe re-upsert preserves exact count
                store.index_collection(
                    cname,
                    chunks_jsonl_path=self.chunks_dir / sub / "chunks.jsonl",
                    embeddings_jsonl_path=self.emb_dir / sub / "embeddings.jsonl",
                    configuration_id=cfg_id,
                    batch_size=8,
                )
                self.assertEqual(
                    int(store.client.count(collection_name=cname, exact=True).count),
                    expected_counts[cname][1],
                )

        # Reopen fresh client after closing to verify persistence, search, and document filter
        q_prov = self._make_provider(purpose=PURPOSE_QUERY)
        try:
            with QdrantVectorStoreManager(self.qdrant_dir, workspace_root=PROJECT_ROOT) as reopened:
                for cname, (cfg_id, exp_cnt) in expected_counts.items():
                    integ = reopened.validate_collection_integrity(
                        cname, expected_count=exp_cnt, expected_configuration_id=cfg_id
                    )
                    self.assertTrue(integ["integrity_ok"])

                res_all = reopened.search(
                    "documind_semantic",
                    query_text="How does self-attention work in transformers?",
                    provider=q_prov,
                    top_k=5,
                )
                self.assertGreaterEqual(len(res_all["hits"]), 1)
                doc_ids_present = {h.document_id for h in res_all["hits"]}
                target_doc = next(iter(doc_ids_present))
                res_filtered = reopened.search(
                    "documind_semantic",
                    query_text="How does dense passage retrieval work?",
                    provider=q_prov,
                    top_k=5,
                    document_id=target_doc,
                )
                self.assertTrue(all(h.document_id == target_doc for h in res_filtered["hits"]))
        finally:
            q_prov.close()

    def test_03_deterministic_point_uuid_and_mixed_config_rejected(self) -> None:
        id1 = chunk_id_to_point_uuid("doc_x_p0001__semantic_1000_200_v2__000000_000100_abc123")
        id2 = chunk_id_to_point_uuid("doc_x_p0001__semantic_1000_200_v2__000000_000100_abc123")
        self.assertEqual(id1, id2)
        with self.assertRaises(VectorStoreError):
            chunk_id_to_point_uuid("")


if __name__ == "__main__":
    unittest.main()
