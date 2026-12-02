"""Real CPU-only FastEmbed provider, SQLite embedding cache, and memory/token guards (Task 3)."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import threading
from typing import Any, Callable, Iterable, Sequence

from app.chunking.chunk_contracts import sha256_text
from app.embeddings.embedding_contracts import (
    EMBEDDING_PROVIDER_STATUS_CONFIGURED,
    REAL_PROVIDER_CLASSIFICATION,
    BaseEmbeddingProvider,
    EmbeddingBatchRequest,
    EmbeddingBatchResponse,
    EmbeddingConfigError,
    EmbeddingProviderExecutionError,
    EmbeddingProviderMetadata,
    EmbeddingValidationError,
    validate_numeric_vector,
)
from app.ingestion.document_validator import _is_link_or_reparse_point
from app.preprocessing.pipeline_validator import (
    _resolve_inside_workspace,
    _resolve_workspace_root,
)

DEFAULT_FASTEMBED_PROVIDER_ID = "fastembed_onnx_cpu"
DEFAULT_FASTEMBED_MODEL_ID = "BAAI/bge-small-en-v1.5"
DEFAULT_EXPECTED_DIMENSION = 384
DEFAULT_MAX_INPUT_TOKENS = 512
DEFAULT_CPU_THREADS = 1
DEFAULT_BATCH_SIZE = 8

DEFAULT_FASTEMBED_CACHE_DIR = Path(".cache") / "fastembed"
DEFAULT_EMBEDDING_CACHE_DB_PATH = Path(".cache") / "embeddings" / "embedding_cache.sqlite3"

PURPOSE_PASSAGE = "passage"
PURPOSE_QUERY = "query"
PURPOSE_SEMANTIC_SENTENCE = "semantic_sentence"
VALID_EMBEDDING_PURPOSES = frozenset(
    {PURPOSE_PASSAGE, PURPOSE_QUERY, PURPOSE_SEMANTIC_SENTENCE}
)

OVERSIZED_POLICY_FAIL_CLOSED = "fail_closed"
OVERSIZED_POLICY_WEIGHTED_WINDOW_POOL = "weighted_window_pool"
VALID_OVERSIZED_POLICIES = frozenset(
    {OVERSIZED_POLICY_FAIL_CLOSED, OVERSIZED_POLICY_WEIGHTED_WINDOW_POOL}
)


class _PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def get_process_memory_metrics() -> dict[str, float]:
    """Return current process RAM (WorkingSet/Peak/Private MB) and OS available RAM on Windows."""
    if os.name != "nt":
        return {}
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.K32GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_PROCESS_MEMORY_COUNTERS_EX),
        wintypes.DWORD,
    ]
    k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL

    pmc = _PROCESS_MEMORY_COUNTERS_EX()
    pmc.cb = ctypes.sizeof(pmc)
    ok = k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    if not ok:
        raise ctypes.WinError(ctypes.get_last_error())

    mem = _MEMORYSTATUSEX()
    mem.dwLength = ctypes.sizeof(mem)
    k32.GlobalMemoryStatusEx(ctypes.byref(mem))

    return {
        "working_set_mb": round(pmc.WorkingSetSize / (1024 * 1024), 2),
        "peak_working_set_mb": round(pmc.PeakWorkingSetSize / (1024 * 1024), 2),
        "private_mb": round(pmc.PrivateUsage / (1024 * 1024), 2),
        "system_total_ram_gb": round(mem.ullTotalPhys / (1024**3), 2),
        "system_available_ram_gb": round(mem.ullAvailPhys / (1024**3), 2),
        "system_memory_load_pct": float(mem.dwMemoryLoad),
    }


def _sha256_file_stream(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(chunk_size), b""):
            h.update(blk)
    return h.hexdigest()


def _resolve_safe_workspace_dir(
    target_dir: Path,
    workspace_resolved: Path,
    *,
    label: str,
) -> Path:
    resolved = _resolve_inside_workspace(target_dir, workspace_resolved, label=label)
    if _is_link_or_reparse_point(resolved):
        raise EmbeddingConfigError(f"{label} directory cannot be a symlink or reparse point: {resolved.name}")
    for forbidden_rel in (Path("data") / "raw", Path("configs")):
        fdir = (workspace_resolved / forbidden_rel).resolve(strict=False)
        if resolved.is_relative_to(fdir) or fdir.is_relative_to(resolved):
            raise EmbeddingConfigError(f"{label} directory cannot overlap protected '{forbidden_rel}'.")
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def compute_embedding_cache_key(
    *,
    provider_fingerprint: str,
    model_id: str,
    model_revision: str,
    embedding_dimension: int,
    normalization_mode: str,
    purpose: str,
    oversized_text_policy: str,
    text_sha256: str,
) -> str:
    """Compute a complete, purpose-bound, config-bound SHA-256 cache key."""
    if purpose not in VALID_EMBEDDING_PURPOSES:
        raise EmbeddingValidationError(
            f"Unsupported embedding purpose {purpose!r}; allowed: {sorted(VALID_EMBEDDING_PURPOSES)}."
        )
    if oversized_text_policy not in VALID_OVERSIZED_POLICIES:
        raise EmbeddingValidationError(
            f"Unsupported oversized_text_policy {oversized_text_policy!r}."
        )
    payload = {
        "cache_schema_version": "1.0.0",
        "provider_fingerprint": provider_fingerprint,
        "model_id": model_id,
        "model_revision": model_revision,
        "embedding_dimension": embedding_dimension,
        "normalization_mode": normalization_mode,
        "purpose": purpose,
        "oversized_text_policy": oversized_text_policy,
        "text_sha256": text_sha256,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class CachedEmbeddingRecord:
    """One verified cache lookup result."""

    cache_key: str
    vector: tuple[float, ...]
    raw_token_count: int
    window_count: int


class SQLiteEmbeddingCache:
    """Deterministic project-local SQLite embedding cache bound to full model + purpose + text identity."""

    def __init__(self, db_path: Path, *, workspace_root: Path | None = None) -> None:
        workspace_resolved = _resolve_workspace_root(workspace_root)
        resolved = _resolve_inside_workspace(db_path, workspace_resolved, label="Embedding cache DB")
        if _is_link_or_reparse_point(resolved):
            raise EmbeddingConfigError("Embedding cache DB cannot be a symlink or reparse point.")
        if resolved.suffix.lower() not in (".sqlite3", ".db"):
            raise EmbeddingConfigError(f"Embedding cache DB must use .sqlite3/.db suffix, got {resolved.name!r}.")
        resolved.parent.mkdir(parents=True, exist_ok=True)
        self._db_path = resolved
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self._db_path), timeout=30.0, check_same_thread=False)
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS embedding_cache (
                    cache_key TEXT PRIMARY KEY,
                    provider_fingerprint TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    model_revision TEXT NOT NULL,
                    purpose TEXT NOT NULL,
                    oversized_text_policy TEXT NOT NULL,
                    embedding_dimension INTEGER NOT NULL,
                    text_sha256 TEXT NOT NULL,
                    raw_token_count INTEGER NOT NULL,
                    window_count INTEGER NOT NULL,
                    vector_json TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL
                )
                """
            )
            self._conn.commit()

    @property
    def db_path(self) -> Path:
        return self._db_path

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def count_entries(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM embedding_cache").fetchone()
        return int(row[0]) if row else 0

    def get_many(
        self,
        keys_and_identities: Sequence[tuple[str, str, str, str, str, str, int, str]],
    ) -> dict[str, CachedEmbeddingRecord]:
        """Fetch cached vectors only when EVERY identity component matches strictly."""
        if not keys_and_identities:
            return {}
        results: dict[str, CachedEmbeddingRecord] = {}
        with self._lock:
            cur = self._conn.cursor()
            for (
                ckey,
                prov_fp,
                model_id,
                model_rev,
                purpose,
                policy,
                dim,
                text_sha,
            ) in keys_and_identities:
                row = cur.execute(
                    """
                    SELECT provider_fingerprint, model_id, model_revision, purpose,
                           oversized_text_policy, embedding_dimension, text_sha256,
                           raw_token_count, window_count, vector_json
                    FROM embedding_cache
                    WHERE cache_key = ?
                    """,
                    (ckey,),
                ).fetchone()
                if row is None:
                    continue
                (
                    r_fp,
                    r_mid,
                    r_mrev,
                    r_purp,
                    r_pol,
                    r_dim,
                    r_tsha,
                    r_toks,
                    r_wins,
                    r_vjson,
                ) = row
                if (
                    r_fp != prov_fp
                    or r_mid != model_id
                    or r_mrev != model_rev
                    or r_purp != purpose
                    or r_pol != policy
                    or int(r_dim) != dim
                    or r_tsha != text_sha
                ):
                    continue
                vec = validate_numeric_vector(
                    json.loads(r_vjson),
                    expected_dimension=dim,
                    vector_label=f"cache[{ckey[:12]}]",
                )
                results[ckey] = CachedEmbeddingRecord(
                    cache_key=ckey,
                    vector=vec,
                    raw_token_count=int(r_toks),
                    window_count=int(r_wins),
                )
        return results

    def put_many(
        self,
        records: Sequence[tuple[str, str, str, str, str, str, int, str, int, int, tuple[float, ...]]],
    ) -> None:
        if not records:
            return
        now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        with self._lock:
            self._conn.executemany(
                """
                INSERT OR REPLACE INTO embedding_cache (
                    cache_key, provider_fingerprint, model_id, model_revision,
                    purpose, oversized_text_policy, embedding_dimension, text_sha256,
                    raw_token_count, window_count, vector_json, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        ckey,
                        prov_fp,
                        model_id,
                        model_rev,
                        purpose,
                        policy,
                        dim,
                        text_sha,
                        raw_toks,
                        win_cnt,
                        json.dumps(list(vec), separators=(",", ":")),
                        now,
                    )
                    for (
                        ckey,
                        prov_fp,
                        model_id,
                        model_rev,
                        purpose,
                        policy,
                        dim,
                        text_sha,
                        raw_toks,
                        win_cnt,
                        vec,
                    ) in records
                ],
            )
            self._conn.commit()


def _load_untruncated_hf_tokenizer(model_dir: Path) -> tuple[Any, int, dict[str, int]]:
    """Load an independent untruncated Tokenizer copy and resolve special-token overhead & max context."""
    from fastembed.common.preprocessor_utils import _resolve_max_context, iter_special_tokens, load_special_tokens
    from tokenizers import AddedToken, Tokenizer

    tok_path = model_dir / "tokenizer.json"
    tok_cfg_path = model_dir / "tokenizer_config.json"
    if not tok_path.is_file() or not tok_cfg_path.is_file():
        raise EmbeddingConfigError(f"Tokenizer files missing inside model directory: {model_dir}")

    tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
    max_context = _resolve_max_context(tok_cfg, model_dir)
    raw_tok = Tokenizer.from_file(str(tok_path))
    raw_tok.no_truncation()

    tokens_map = load_special_tokens(model_dir)
    for token in iter_special_tokens(tokens_map):
        if isinstance(token, str):
            raw_tok.add_special_tokens([token])
        elif isinstance(token, dict):
            raw_tok.add_special_tokens([AddedToken(**token)])

    empty_with_special = len(raw_tok.encode("", add_special_tokens=True).ids)
    token_overhead = {
        "max_context_tokens": int(max_context),
        "special_tokens_per_input": int(empty_with_special),
    }
    return raw_tok, int(max_context), token_overhead


def _l2_normalize_weighted_sum(
    vectors: Sequence[tuple[float, ...]],
    weights: Sequence[int],
    *,
    expected_dimension: int,
) -> tuple[float, ...]:
    if not vectors or len(vectors) != len(weights):
        raise EmbeddingValidationError("vectors and weights must be non-empty and match in length.")
    total_w = float(sum(max(1, w) for w in weights))
    accum = [
        math.fsum(vectors[v_idx][d] * max(1, weights[v_idx]) for v_idx in range(len(vectors))) / total_w
        for d in range(expected_dimension)
    ]
    norm = math.hypot(*accum)
    if norm == 0.0 or not math.isfinite(norm):
        raise EmbeddingValidationError("Weighted sub-window vector pooling produced zero or non-finite norm.")
    unit = tuple(val / norm for val in accum)
    return validate_numeric_vector(
        unit,
        expected_dimension=expected_dimension,
        vector_label="pooled_window_vector",
    )


class FastEmbedProvider(BaseEmbeddingProvider):
    """Real CPU-only FastEmbed provider implementing EmbeddingProvider with caching & no silent truncation."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_FASTEMBED_MODEL_ID,
        provider_id: str = DEFAULT_FASTEMBED_PROVIDER_ID,
        cache_dir: Path = DEFAULT_FASTEMBED_CACHE_DIR,
        cache_db_path: Path | None = DEFAULT_EMBEDDING_CACHE_DB_PATH,
        workspace_root: Path | None = None,
        threads: int = DEFAULT_CPU_THREADS,
        batch_size: int = DEFAULT_BATCH_SIZE,
        local_files_only: bool = False,
        default_purpose: str = PURPOSE_SEMANTIC_SENTENCE,
        oversized_text_policy: str = OVERSIZED_POLICY_FAIL_CLOSED,
        query_instruction: str = "",
        expected_dimension: int = DEFAULT_EXPECTED_DIMENSION,
        _backend_override: Any = None,
        _count_tokens_fn_override: Callable[[str], int] | None = None,
        _model_dir_override: Path | None = None,
    ) -> None:
        if threads <= 0 or isinstance(threads, bool):
            raise EmbeddingConfigError(f"threads must be a positive int, got {threads!r}.")
        if batch_size <= 0 or isinstance(batch_size, bool):
            raise EmbeddingConfigError(f"batch_size must be a positive int, got {batch_size!r}.")
        if default_purpose not in VALID_EMBEDDING_PURPOSES:
            raise EmbeddingConfigError(f"Invalid default_purpose {default_purpose!r}.")
        if oversized_text_policy not in VALID_OVERSIZED_POLICIES:
            raise EmbeddingConfigError(f"Invalid oversized_text_policy {oversized_text_policy!r}.")
        if not isinstance(query_instruction, str):
            raise EmbeddingConfigError("query_instruction must be a string.")

        self._workspace_resolved = _resolve_workspace_root(workspace_root)
        self._cache_dir = _resolve_safe_workspace_dir(
            cache_dir, self._workspace_resolved, label="FastEmbed cache"
        )
        self._threads = int(threads)
        self._batch_size = int(batch_size)
        self._default_purpose = default_purpose
        self._oversized_text_policy = oversized_text_policy
        self._query_instruction = query_instruction
        self._expected_dimension = int(expected_dimension)

        self._cache: SQLiteEmbeddingCache | None = (
            SQLiteEmbeddingCache(cache_db_path, workspace_root=self._workspace_resolved)
            if cache_db_path is not None
            else None
        )

        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        if _backend_override is not None:
            self._backend = _backend_override
            model_dir = _model_dir_override
            self._untruncated_tokenizer = None
            self._token_count_override = _count_tokens_fn_override
            self._max_input_tokens = DEFAULT_MAX_INPUT_TOKENS
            self._special_tokens_overhead = 2
            artifact_hashes = {"backend": "injected_test_backend"}
            model_revision = "injected-test-revision"
            hf_source = "injected_test_source"
        else:
            from fastembed import TextEmbedding

            supported = [
                m for m in TextEmbedding.list_supported_models() if m["model"] == model_id
            ]
            if not supported:
                raise EmbeddingConfigError(
                    f"Model {model_id!r} is not in FastEmbed supported model registry."
                )
            desc = supported[0]
            hf_source = str((desc.get("sources") or {}).get("hf") or model_id)
            if int(desc["dim"]) != self._expected_dimension:
                raise EmbeddingConfigError(
                    f"Model {model_id!r} dimension {desc['dim']} != expected {self._expected_dimension}."
                )
            self._backend = TextEmbedding(
                model_name=model_id,
                cache_dir=str(self._cache_dir),
                threads=self._threads,
                providers=["CPUExecutionProvider"],
                cuda=False,
                local_files_only=local_files_only,
            )
            model_dir = Path(self._backend.model._model_dir)
            self._untruncated_tokenizer, max_ctx, tok_overhead = _load_untruncated_hf_tokenizer(model_dir)
            self._token_count_override = None
            self._max_input_tokens = max_ctx
            self._special_tokens_overhead = tok_overhead["special_tokens_per_input"]

            artifact_hashes = {
                str(p.relative_to(model_dir)).replace("\\", "/"): {
                    "size_bytes": p.stat().st_size,
                    "sha256": _sha256_file_stream(p),
                }
                for p in sorted(model_dir.rglob("*"))
                if p.is_file()
            }
            if model_dir.parent.name == "snapshots" and len(model_dir.name) >= 7:
                model_revision = model_dir.name
            else:
                digest = hashlib.sha256(
                    json.dumps(artifact_hashes, sort_keys=True, separators=(",", ":")).encode("utf-8")
                ).hexdigest()
                model_revision = f"local-{digest[:16]}"

        self._model_dir = model_dir
        self._model_artifact_manifest = artifact_hashes
        model_artifacts_sha = hashlib.sha256(
            json.dumps(artifact_hashes, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        self._metadata = EmbeddingProviderMetadata(
            provider_id=provider_id,
            model_id=model_id,
            model_revision=model_revision,
            embedding_dimension=self._expected_dimension,
            provider_status=EMBEDDING_PROVIDER_STATUS_CONFIGURED,
            is_mock=False,
            normalization_mode="l2_unit",
            provider_config={
                "hf_source_repo": hf_source,
                "execution_provider": "CPUExecutionProvider",
                "threads": self._threads,
                "batch_size": self._batch_size,
                "max_sequence_length": self._max_input_tokens,
                "boundary_symbol_overhead": self._special_tokens_overhead,
                "query_instruction": self._query_instruction,
                "model_artifacts_sha256": model_artifacts_sha,
            },
        )
        self._windowed_events: list[dict[str, Any]] = []
        self._cache_hits = 0
        self._cache_misses = 0

    @property
    def metadata(self) -> EmbeddingProviderMetadata:
        return self._metadata

    @property
    def cache_db_path(self) -> Path | None:
        return self._cache.db_path if self._cache is not None else None

    @property
    def model_dir(self) -> Path | None:
        return self._model_dir

    @property
    def max_input_tokens(self) -> int:
        return self._max_input_tokens

    @property
    def model_artifact_manifest(self) -> dict[str, Any]:
        return dict(self._model_artifact_manifest)

    @property
    def cache_stats(self) -> dict[str, Any]:
        return {
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
            "cache_entries_total": self._cache.count_entries() if self._cache is not None else 0,
        }

    @property
    def windowed_events(self) -> list[dict[str, Any]]:
        return list(self._windowed_events)

    def close(self) -> None:
        if self._cache is not None:
            self._cache.close()

    def _format_text(self, text: str, purpose: str) -> str:
        if purpose == PURPOSE_QUERY and self._query_instruction:
            return f"{self._query_instruction}{text}"
        return text

    def count_tokens(self, text: str, *, purpose: str = PURPOSE_PASSAGE) -> int:
        """Count true untruncated tokens (including [CLS]/[SEP] and query instruction if any)."""
        if not isinstance(text, str):
            raise EmbeddingValidationError(f"text must be str, got {type(text).__name__}.")
        formatted = self._format_text(text, purpose)
        if self._token_count_override is not None:
            return int(self._token_count_override(formatted))
        assert self._untruncated_tokenizer is not None
        return len(self._untruncated_tokenizer.encode(formatted, add_special_tokens=True).ids)

    def _partition_text_to_token_windows(self, formatted_text: str) -> list[tuple[str, int]]:
        """Losslessly split an oversized formatted string into contiguous windows each <= max_input_tokens."""
        n = len(formatted_text)
        pos = 0
        windows: list[tuple[str, int]] = []
        while pos < n:
            lo = pos + 1
            hi = n
            best_end = lo
            best_tok = self.count_tokens(formatted_text[pos:lo], purpose=PURPOSE_PASSAGE)
            if best_tok > self._max_input_tokens:
                raise EmbeddingValidationError(
                    f"Single character at offset {pos} exceeds max_input_tokens={self._max_input_tokens}."
                )
            while lo <= hi:
                mid = (lo + hi) // 2
                toks = self.count_tokens(formatted_text[pos:mid], purpose=PURPOSE_PASSAGE)
                if toks <= self._max_input_tokens:
                    best_end = mid
                    best_tok = toks
                    lo = mid + 1
                else:
                    hi = mid - 1
            # Prefer a nearby whitespace break if inside the trailing 20% of the span (clean split, zero loss)
            if best_end < n:
                min_snap = pos + int((best_end - pos) * 0.8)
                for k in range(best_end, min_snap, -1):
                    if formatted_text[k - 1].isspace():
                        best_end = k
                        best_tok = self.count_tokens(formatted_text[pos:best_end], purpose=PURPOSE_PASSAGE)
                        break
            slice_text = formatted_text[pos:best_end]
            windows.append((slice_text, best_tok))
            pos = best_end
        return windows

    def _run_backend_batches(
        self,
        formatted_texts: Sequence[str],
        *,
        purpose: str,
        batch_size: int,
    ) -> list[tuple[float, ...]]:
        vectors: list[tuple[float, ...]] = []
        total = len(formatted_texts)
        for start in range(0, total, batch_size):
            batch = list(formatted_texts[start : start + batch_size])
            try:
                if purpose == PURPOSE_QUERY and hasattr(self._backend, "query_embed"):
                    raw_iter: Iterable[Any] = self._backend.query_embed(batch, batch_size=len(batch), parallel=None)
                elif hasattr(self._backend, "passage_embed"):
                    raw_iter = self._backend.passage_embed(batch, batch_size=len(batch), parallel=None)
                else:
                    raw_iter = self._backend.embed(batch, batch_size=len(batch), parallel=None)
                batch_list = list(raw_iter)
            except EmbeddingConfigError:
                raise
            except EmbeddingValidationError:
                raise
            except Exception as exc:
                raise EmbeddingProviderExecutionError(
                    f"FastEmbed inference failed on batch [{start}:{start + len(batch)}]: {exc}"
                ) from exc

            if len(batch_list) != len(batch):
                raise EmbeddingProviderExecutionError(
                    f"FastEmbed returned {len(batch_list)} vectors for batch of {len(batch)} inputs."
                )
            for b_idx, raw_vec in enumerate(batch_list):
                vec_list = raw_vec.tolist() if hasattr(raw_vec, "tolist") else list(raw_vec)
                vectors.append(
                    validate_numeric_vector(
                        vec_list,
                        expected_dimension=self._expected_dimension,
                        vector_label=f"fastembed[{start + b_idx}]",
                    )
                )
        return vectors

    def embed_texts_with_details(
        self,
        texts: Sequence[str],
        *,
        purpose: str | None = None,
        batch_size: int | None = None,
        oversized_text_policy: str | None = None,
    ) -> dict[str, Any]:
        """Embed texts with purpose binding, cache lookup/store, and strict no-truncation enforcement."""
        req = EmbeddingBatchRequest(texts=tuple(texts))
        eff_purpose = self._default_purpose if purpose is None else purpose
        if eff_purpose not in VALID_EMBEDDING_PURPOSES:
            raise EmbeddingConfigError(f"Unsupported embedding purpose {eff_purpose!r}.")

        eff_batch = self._batch_size if batch_size is None else int(batch_size)
        if eff_batch <= 0 or isinstance(batch_size, bool):
            raise EmbeddingConfigError(f"batch_size must be positive int, got {batch_size!r}.")

        eff_policy = self._oversized_text_policy if oversized_text_policy is None else oversized_text_policy
        if eff_policy not in VALID_OVERSIZED_POLICIES:
            raise EmbeddingConfigError(f"Unsupported oversized_text_policy {eff_policy!r}.")
        if eff_purpose == PURPOSE_QUERY and eff_policy != OVERSIZED_POLICY_FAIL_CLOSED:
            raise EmbeddingConfigError("Queries must always use oversized_text_policy='fail_closed'.")

        prov_fp = self._metadata.compute_provider_fingerprint()
        model_id = self._metadata.model_id
        model_rev = self._metadata.model_revision
        dim = self._metadata.embedding_dimension
        norm_mode = self._metadata.normalization_mode

        text_shas = [sha256_text(t) for t in req.texts]
        cache_keys = [
            compute_embedding_cache_key(
                provider_fingerprint=prov_fp,
                model_id=model_id,
                model_revision=model_rev,
                embedding_dimension=dim,
                normalization_mode=norm_mode,
                purpose=eff_purpose,
                oversized_text_policy=eff_policy,
                text_sha256=t_sha,
            )
            for t_sha in text_shas
        ]

        cached_map: dict[str, CachedEmbeddingRecord] = {}
        if self._cache is not None:
            cached_map = self._cache.get_many(
                [
                    (ck, prov_fp, model_id, model_rev, eff_purpose, eff_policy, dim, t_sha)
                    for ck, t_sha in zip(cache_keys, text_shas)
                ]
            )

        out_vectors: list[tuple[float, ...] | None] = [None] * len(req.texts)
        raw_token_counts: list[int] = [0] * len(req.texts)
        window_counts: list[int] = [1] * len(req.texts)
        miss_indices: list[int] = []

        for idx, ck in enumerate(cache_keys):
            hit = cached_map.get(ck)
            if hit is not None:
                out_vectors[idx] = hit.vector
                raw_token_counts[idx] = hit.raw_token_count
                window_counts[idx] = hit.window_count
                self._cache_hits += 1
            else:
                miss_indices.append(idx)
                self._cache_misses += 1

        new_cache_rows: list[tuple[str, str, str, str, str, str, int, str, int, int, tuple[float, ...]]] = []
        run_window_events: list[dict[str, Any]] = []

        if miss_indices:
            direct_indices: list[int] = []
            direct_formatted: list[str] = []
            windowed_jobs: list[tuple[int, list[tuple[str, int]]]] = []

            for idx in miss_indices:
                formatted = self._format_text(req.texts[idx], eff_purpose)
                n_tok = self.count_tokens(req.texts[idx], purpose=eff_purpose)
                raw_token_counts[idx] = n_tok
                if n_tok <= self._max_input_tokens:
                    direct_indices.append(idx)
                    direct_formatted.append(formatted)
                elif eff_policy == OVERSIZED_POLICY_FAIL_CLOSED:
                    raise EmbeddingValidationError(
                        f"Input at batch index {idx} has {n_tok} tokens (including special tokens / instruction), "
                        f"exceeding max_input_tokens={self._max_input_tokens}; silent truncation is disabled."
                    )
                else:
                    wins = self._partition_text_to_token_windows(formatted)
                    window_counts[idx] = len(wins)
                    windowed_jobs.append((idx, wins))
                    evt = {
                        "purpose": eff_purpose,
                        "text_sha256": text_shas[idx],
                        "raw_token_count": n_tok,
                        "window_count": len(wins),
                        "window_token_counts": [w_tok for _, w_tok in wins],
                        "policy": OVERSIZED_POLICY_WEIGHTED_WINDOW_POOL,
                    }
                    run_window_events.append(evt)
                    self._windowed_events.append(evt)

            if direct_formatted:
                dir_vecs = self._run_backend_batches(
                    direct_formatted, purpose=eff_purpose, batch_size=eff_batch
                )
                for idx, vec in zip(direct_indices, dir_vecs):
                    out_vectors[idx] = vec
                    new_cache_rows.append(
                        (
                            cache_keys[idx],
                            prov_fp,
                            model_id,
                            model_rev,
                            eff_purpose,
                            eff_policy,
                            dim,
                            text_shas[idx],
                            raw_token_counts[idx],
                            1,
                            vec,
                        )
                    )

            for idx, wins in windowed_jobs:
                win_texts = [wt for wt, _ in wins]
                win_weights = [max(1, wt_cnt - self._special_tokens_overhead) for _, wt_cnt in wins]
                win_vecs = self._run_backend_batches(
                    win_texts, purpose=eff_purpose, batch_size=eff_batch
                )
                pooled = _l2_normalize_weighted_sum(
                    win_vecs, win_weights, expected_dimension=dim
                )
                out_vectors[idx] = pooled
                new_cache_rows.append(
                    (
                        cache_keys[idx],
                        prov_fp,
                        model_id,
                        model_rev,
                        eff_purpose,
                        eff_policy,
                        dim,
                        text_shas[idx],
                        raw_token_counts[idx],
                        len(wins),
                        pooled,
                    )
                )

            if self._cache is not None and new_cache_rows:
                self._cache.put_many(new_cache_rows)

        final_vectors = tuple(v for v in out_vectors if v is not None)
        if len(final_vectors) != len(req.texts):
            raise EmbeddingProviderExecutionError("Missing vector(s) after embedding resolution.")

        response = EmbeddingBatchResponse(
            vectors=final_vectors,
            metadata=self._metadata,
            ordered_indices=req.input_indices,
            is_mock=False,
            classification=REAL_PROVIDER_CLASSIFICATION,
        )
        return {
            "response": response,
            "purpose": eff_purpose,
            "oversized_text_policy": eff_policy,
            "cache_hits_in_call": len(req.texts) - len(miss_indices),
            "cache_misses_in_call": len(miss_indices),
            "raw_token_counts": raw_token_counts,
            "window_counts": window_counts,
            "windowed_events": run_window_events,
            "text_sha256s": text_shas,
            "cache_keys": cache_keys,
        }

    def embed_batch(self, texts: Sequence[str]) -> EmbeddingBatchResponse:
        """Implement EmbeddingProvider contract using default_purpose and configured policy."""
        return self.embed_texts_with_details(texts)["response"]

    def embed_passages(
        self,
        texts: Sequence[str],
        *,
        batch_size: int | None = None,
        oversized_text_policy: str | None = None,
    ) -> EmbeddingBatchResponse:
        return self.embed_texts_with_details(
            texts,
            purpose=PURPOSE_PASSAGE,
            batch_size=batch_size,
            oversized_text_policy=oversized_text_policy,
        )["response"]

    def embed_queries(
        self,
        queries: Sequence[str] | str,
        *,
        batch_size: int | None = None,
    ) -> EmbeddingBatchResponse:
        seq = [queries] if isinstance(queries, str) else list(queries)
        return self.embed_texts_with_details(
            seq,
            purpose=PURPOSE_QUERY,
            batch_size=batch_size,
            oversized_text_policy=OVERSIZED_POLICY_FAIL_CLOSED,
        )["response"]

    def embed_sentences(
        self,
        sentences: Sequence[str],
        *,
        batch_size: int | None = None,
        oversized_text_policy: str | None = None,
    ) -> EmbeddingBatchResponse:
        return self.embed_texts_with_details(
            sentences,
            purpose=PURPOSE_SEMANTIC_SENTENCE,
            batch_size=batch_size,
            oversized_text_policy=oversized_text_policy,
        )["response"]


__all__ = [
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_CPU_THREADS",
    "DEFAULT_EMBEDDING_CACHE_DB_PATH",
    "DEFAULT_EXPECTED_DIMENSION",
    "DEFAULT_FASTEMBED_CACHE_DIR",
    "DEFAULT_FASTEMBED_MODEL_ID",
    "DEFAULT_FASTEMBED_PROVIDER_ID",
    "DEFAULT_MAX_INPUT_TOKENS",
    "OVERSIZED_POLICY_FAIL_CLOSED",
    "OVERSIZED_POLICY_WEIGHTED_WINDOW_POOL",
    "PURPOSE_PASSAGE",
    "PURPOSE_QUERY",
    "PURPOSE_SEMANTIC_SENTENCE",
    "VALID_EMBEDDING_PURPOSES",
    "VALID_OVERSIZED_POLICIES",
    "CachedEmbeddingRecord",
    "FastEmbedProvider",
    "SQLiteEmbeddingCache",
    "compute_embedding_cache_key",
    "get_process_memory_metrics",
]
