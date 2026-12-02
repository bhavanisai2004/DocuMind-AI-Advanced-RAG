"""Persistent per-strategy Okapi BM25 keyword indexer and retriever using FastEmbed tokenizers."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, Sequence

from fastembed.common.utils import remove_non_alphanumeric
from fastembed.sparse.utils.tokenizer import SimpleTokenizer
from py_rust_stemmers import SnowballStemmer

from app.chunking.strategy_registry import StrategyRegistryEntry, build_chunking_strategy_registry
from app.ingestion.document_validator import _atomic_write_json, _is_link_or_reparse_point, calculate_sha256
from app.preprocessing.pipeline_validator import (
    _configure_utf8_streams,
    _resolve_inside_workspace,
    _resolve_workspace_root,
)
from app.vector_store.qdrant_store import SearchHit

BM25_SCHEMA_VERSION = "1.0.0"
DEFAULT_BM25_STORAGE_PATH = Path("data") / "vector_store" / "bm25"
DEFAULT_BM25_K1 = 1.5
DEFAULT_BM25_B = 0.75
DEFAULT_BM25_BACKEND = "fastembed_snowball_okapi"

_BM25_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
        "had", "has", "have", "he", "her", "his", "if", "in", "into", "is", "it",
        "its", "not", "of", "on", "or", "our", "she", "that", "the", "their",
        "them", "then", "there", "these", "they", "this", "those", "to", "was",
        "we", "were", "which", "who", "will", "with", "you", "your",
    }
)

_SOFT_HYPHEN_RE = re.compile(r"([A-Za-z])-\s*\r?\n\s*([A-Za-z])")
_DEFAULT_STEMMER = SnowballStemmer("english")


class BM25IndexError(RuntimeError):
    """Raised when BM25 keyword index creation, loading, or querying fails."""


def tokenize_bm25_text(
    text: str,
    *,
    stopwords: frozenset[str] = _BM25_STOPWORDS,
    stemmer: SnowballStemmer = _DEFAULT_STEMMER,
    max_token_len: int = 40,
) -> list[str]:
    """Tokenize and Snowball-stem text cleanly while preserving dehyphenated PDF words."""
    if not text:
        return []
    rejoined = _SOFT_HYPHEN_RE.sub(r"\1\2", text)
    cleaned = remove_non_alphanumeric(rejoined)
    raw_tokens = SimpleTokenizer.tokenize(cleaned)
    out: list[str] = []
    for tok in raw_tokens:
        low = tok.lower()
        if not low or len(low) > max_token_len or low in stopwords:
            continue
        stemmed = stemmer.stem_word(low)
        if stemmed:
            out.append(stemmed)
    return out


def _resolve_safe_bm25_dir(storage_path: Path, workspace_resolved: Path) -> Path:
    resolved = _resolve_inside_workspace(
        storage_path, workspace_resolved, label="BM25 persistent storage"
    )
    if _is_link_or_reparse_point(resolved):
        raise BM25IndexError("BM25 storage directory cannot be a symlink or reparse point.")
    for forbidden_rel in (Path("data") / "raw", Path("configs"), Path("data") / "processed"):
        fdir = (workspace_resolved / forbidden_rel).resolve(strict=False)
        if resolved.is_relative_to(fdir) or fdir.is_relative_to(resolved):
            raise BM25IndexError(f"BM25 storage cannot overlap protected '{forbidden_rel}'.")
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


@dataclass
class BM25CollectionIndex:
    """In-memory inverted Okapi BM25 index bound strictly to one chunking configuration."""

    configuration_id: str
    collection_name: str
    output_subdir: str
    chunks_jsonl_sha256: str
    k1: float
    b: float
    avg_doc_len: float
    doc_count: int
    documents: list[dict[str, Any]]
    doc_lengths: list[int]
    idf: dict[str, float]
    postings: dict[str, list[tuple[int, int]]]

    @classmethod
    def build_from_chunks_jsonl(
        cls,
        *,
        chunks_jsonl_path: Path,
        configuration_id: str,
        collection_name: str,
        output_subdir: str,
        k1: float = DEFAULT_BM25_K1,
        b: float = DEFAULT_BM25_B,
    ) -> BM25CollectionIndex:
        if not chunks_jsonl_path.is_file() or _is_link_or_reparse_point(chunks_jsonl_path):
            raise BM25IndexError(f"Chunks file is missing or unsafe: {chunks_jsonl_path}")
        chunks_sha = calculate_sha256(chunks_jsonl_path)

        documents: list[dict[str, Any]] = []
        doc_lengths: list[int] = []
        df_counts: defaultdict[str, int] = defaultdict(int)
        postings: defaultdict[str, list[tuple[int, int]]] = defaultdict(list)

        with chunks_jsonl_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                if rec.get("configuration_id") != configuration_id:
                    raise BM25IndexError(
                        f"Mixed configuration_id {rec.get('configuration_id')!r} in '{configuration_id}' index."
                    )
                doc_idx = len(documents)
                text = str(rec.get("chunk_text", ""))
                # Include document title with chunk text carefully? Keep keyword index scoped cleanly
                # to chunk_text so BM25 reflects actual retrieved passage text tokens faithfully.
                tokens = tokenize_bm25_text(text)
                tf_map = Counter(tokens)
                doc_len = len(tokens)
                for term, tf in tf_map.items():
                    df_counts[term] += 1
                    postings[term].append((doc_idx, int(tf)))

                doc_lengths.append(doc_len)
                documents.append(
                    {
                        "chunk_id": str(rec["chunk_id"]),
                        "document_id": str(rec["document_id"]),
                        "filename": rec.get("filename"),
                        "title": rec.get("title"),
                        "page_number": int(rec["page_number"]),
                        "page_id": str(rec["page_id"]),
                        "cleaned_start_offset": int(rec.get("cleaned_start_offset", 0)),
                        "cleaned_end_offset": int(rec.get("cleaned_end_offset", 0)),
                        "configuration_id": str(rec["configuration_id"]),
                        "chunk_text": text,
                        "quality_warnings": list(rec.get("quality_warnings", [])),
                    }
                )

        n_docs = len(documents)
        avg_len = (sum(doc_lengths) / n_docs) if n_docs > 0 else 0.0
        idf: dict[str, float] = {}
        for term, df in df_counts.items():
            # Non-negative Robertson/Sparck Jones BM25+ style stabilized IDF
            idf[term] = math.log(((n_docs - df + 0.5) / (df + 0.5)) + 1.0)

        return cls(
            configuration_id=configuration_id,
            collection_name=collection_name,
            output_subdir=output_subdir,
            chunks_jsonl_sha256=chunks_sha,
            k1=float(k1),
            b=float(b),
            avg_doc_len=avg_len,
            doc_count=n_docs,
            documents=documents,
            doc_lengths=doc_lengths,
            idf=idf,
            postings=dict(postings),
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "bm25_schema_version": BM25_SCHEMA_VERSION,
            "backend": DEFAULT_BM25_BACKEND,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "configuration_id": self.configuration_id,
            "collection_name": self.collection_name,
            "output_subdir": self.output_subdir,
            "chunks_jsonl_sha256": self.chunks_jsonl_sha256,
            "k1": self.k1,
            "b": self.b,
            "avg_doc_len": self.avg_doc_len,
            "doc_count": self.doc_count,
            "vocab_size": len(self.idf),
            "documents": self.documents,
            "doc_lengths": self.doc_lengths,
            "idf": self.idf,
            "postings": self.postings,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> BM25CollectionIndex:
        postings = {
            term: [(int(idx), int(tf)) for idx, tf in plist]
            for term, plist in payload["postings"].items()
        }
        return cls(
            configuration_id=str(payload["configuration_id"]),
            collection_name=str(payload["collection_name"]),
            output_subdir=str(payload["output_subdir"]),
            chunks_jsonl_sha256=str(payload["chunks_jsonl_sha256"]),
            k1=float(payload["k1"]),
            b=float(payload["b"]),
            avg_doc_len=float(payload["avg_doc_len"]),
            doc_count=int(payload["doc_count"]),
            documents=list(payload["documents"]),
            doc_lengths=[int(x) for x in payload["doc_lengths"]],
            idf={str(k): float(v) for k, v in payload["idf"].items()},
            postings=postings,
        )

    def search(
        self,
        query_text: str,
        *,
        top_k: int = 5,
        document_id: str | None = None,
    ) -> tuple[list[SearchHit], float]:
        """Execute Top-K Okapi BM25 keyword search (positive-score matches ordered descending)."""
        if not isinstance(query_text, str) or not query_text.strip():
            raise BM25IndexError("query_text must be a non-empty string.")
        t0 = time.perf_counter()
        q_tokens = tokenize_bm25_text(query_text)
        scores: defaultdict[int, float] = defaultdict(float)
        avgdl = self.avg_doc_len if self.avg_doc_len > 0 else 1.0

        # Score matching documents cleanly using pre-indexed inverted postings
        q_counts = Counter(q_tokens)
        for term, q_tf in q_counts.items():
            plist = self.postings.get(term)
            if not plist:
                continue
            term_idf = self.idf.get(term, 0.0)
            for doc_idx, tf in plist:
                if document_id is not None and self.documents[doc_idx]["document_id"] != document_id:
                    continue
                dl = self.doc_lengths[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                tf_weight = (tf * (self.k1 + 1.0)) / denom if denom > 0 else 0.0
                # Include bounded query term repetition weight when repeated cleanly
                scores[doc_idx] += term_idf * tf_weight * (1.0 if q_tf == 1 else min(2.0, 1.0 + 0.25 * (q_tf - 1)))

        ranked = sorted(
            scores.items(),
            key=lambda kv: (-kv[1], self.documents[kv[0]]["chunk_id"]),
        )[: int(top_k)]

        hits: list[SearchHit] = []
        for rank_idx, (doc_idx, score_val) in enumerate(ranked, start=1):
            doc = self.documents[doc_idx]
            hits.append(
                SearchHit(
                    rank=rank_idx,
                    score=round(float(score_val), 6),
                    point_id=f"bm25:{doc['chunk_id']}",
                    chunk_id=doc["chunk_id"],
                    document_id=doc["document_id"],
                    filename=doc["filename"],
                    title=doc["title"],
                    page_number=int(doc["page_number"]),
                    page_id=doc["page_id"],
                    cleaned_start_offset=int(doc["cleaned_start_offset"]),
                    cleaned_end_offset=int(doc["cleaned_end_offset"]),
                    configuration_id=doc["configuration_id"],
                    chunk_text=doc["chunk_text"],
                    quality_warnings=list(doc["quality_warnings"]),
                )
            )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return hits, latency_ms


class BM25StoreManager:
    """Manages four isolated persistent BM25 keyword indexes matching the chunk strategies."""

    def __init__(
        self,
        storage_path: Path = DEFAULT_BM25_STORAGE_PATH,
        *,
        workspace_root: Path | None = None,
        registry_entries: list[StrategyRegistryEntry] | None = None,
    ) -> None:
        self._workspace_resolved = _resolve_workspace_root(workspace_root)
        self._storage_path = _resolve_safe_bm25_dir(storage_path, self._workspace_resolved)
        self._entries = (
            registry_entries
            if registry_entries is not None
            else build_chunking_strategy_registry(workspace_root=self._workspace_resolved)
        )
        self._by_config_id = {e.configuration_id: e for e in self._entries}
        self._cache: dict[str, BM25CollectionIndex] = {}

    @property
    def storage_path(self) -> Path:
        return self._storage_path

    def _index_file_path(self, entry: StrategyRegistryEntry) -> Path:
        return self._storage_path / entry.output_subdir / "bm25_index.json"

    def build_and_save_index(
        self,
        configuration_id: str,
        *,
        chunks_jsonl_path: Path | None = None,
        k1: float = DEFAULT_BM25_K1,
        b: float = DEFAULT_BM25_B,
    ) -> dict[str, Any]:
        entry = self._by_config_id.get(configuration_id)
        if entry is None:
            raise BM25IndexError(f"Unknown configuration_id {configuration_id!r}.")
        resolved_chunks = (
            self._workspace_resolved / entry.chunks_jsonl_path
            if chunks_jsonl_path is None
            else _resolve_inside_workspace(chunks_jsonl_path, self._workspace_resolved, label="Chunks JSONL")
        )
        idx = BM25CollectionIndex.build_from_chunks_jsonl(
            chunks_jsonl_path=resolved_chunks,
            configuration_id=entry.configuration_id,
            collection_name=entry.qdrant_collection_name,
            output_subdir=entry.output_subdir,
            k1=k1,
            b=b,
        )
        out_path = self._index_file_path(entry)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(idx.to_payload(), out_path)
        self._cache[configuration_id] = idx
        return {
            "configuration_id": entry.configuration_id,
            "collection_name": entry.qdrant_collection_name,
            "output_subdir": entry.output_subdir,
            "doc_count": idx.doc_count,
            "vocab_size": len(idx.idf),
            "avg_doc_len": round(idx.avg_doc_len, 2),
            "chunks_jsonl_sha256": idx.chunks_jsonl_sha256,
            "index_sha256": calculate_sha256(out_path),
            "index_size_bytes": out_path.stat().st_size,
        }

    def build_all_indexes(self, *, k1: float = DEFAULT_BM25_K1, b: float = DEFAULT_BM25_B) -> dict[str, Any]:
        t0 = time.perf_counter()
        built = [
            self.build_and_save_index(entry.configuration_id, k1=k1, b=b)
            for entry in self._entries
        ]
        return {
            "bm25_backend": DEFAULT_BM25_BACKEND,
            "storage_path": str(self._storage_path),
            "k1": k1,
            "b": b,
            "duration_seconds": round(time.perf_counter() - t0, 3),
            "indexes": built,
        }

    def get_index(self, configuration_id: str, *, auto_build: bool = True) -> BM25CollectionIndex:
        if configuration_id in self._cache:
            return self._cache[configuration_id]
        entry = self._by_config_id.get(configuration_id)
        if entry is None:
            raise BM25IndexError(f"Unknown configuration_id {configuration_id!r}.")
        idx_path = self._index_file_path(entry)
        if idx_path.is_file() and not _is_link_or_reparse_point(idx_path):
            payload = json.loads(idx_path.read_text(encoding="utf-8"))
            chunks_p = self._workspace_resolved / entry.chunks_jsonl_path
            if chunks_p.is_file() and payload.get("chunks_jsonl_sha256") == calculate_sha256(chunks_p):
                idx = BM25CollectionIndex.from_payload(payload)
                self._cache[configuration_id] = idx
                return idx
        if not auto_build:
            raise BM25IndexError(
                f"BM25 index for '{configuration_id}' is missing or stale at '{idx_path}'."
            )
        self.build_and_save_index(configuration_id)
        return self._cache[configuration_id]

    def search(
        self,
        configuration_id: str,
        *,
        query_text: str,
        top_k: int = 5,
        document_id: str | None = None,
    ) -> dict[str, Any]:
        idx = self.get_index(configuration_id)
        hits, latency_ms = idx.search(query_text, top_k=top_k, document_id=document_id)
        return {
            "configuration_id": configuration_id,
            "collection_name": idx.collection_name,
            "query_text": query_text,
            "document_id_filter": document_id,
            "top_k": int(top_k),
            "latency_ms": latency_ms,
            "hits": hits,
        }


def main(argv: Sequence[str] | None = None) -> int:
    _configure_utf8_streams()
    parser = argparse.ArgumentParser(
        prog="python -m app.rag.bm25_retriever",
        description="Build or query persistent BM25 keyword indexes across all 4 collections.",
    )
    parser.add_argument("--build-all", action="store_true")
    parser.add_argument("--query", type=str, default=None)
    parser.add_argument("--config-id", type=str, default="SEMANTIC_1000_200_V2")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args(argv)
    try:
        mgr = BM25StoreManager()
        if args.build_all:
            print(json.dumps(mgr.build_all_indexes(), indent=2))
        if args.query:
            res = mgr.search(args.config_id, query_text=args.query, top_k=args.top_k)
            print(
                json.dumps(
                    {
                        "configuration_id": res["configuration_id"],
                        "latency_ms": res["latency_ms"],
                        "hits": [
                            {
                                "rank": h.rank,
                                "score": h.score,
                                "chunk_id": h.chunk_id,
                                "title": h.title,
                                "page_number": h.page_number,
                            }
                            for h in res["hits"]
                        ],
                    },
                    indent=2,
                )
            )
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
