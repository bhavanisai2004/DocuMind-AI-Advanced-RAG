"""Sequential passage embedding pipeline across all four chunking strategies (Task 5)."""

from __future__ import annotations

import argparse
from pathlib import Path
import gc
import json
import sys
import tempfile
import time
from typing import Any

from app.chunking.chunk_contracts import (
    CHUNKING_ARTIFACT_VERIFIED,
    DEFAULT_CHUNKING_CONFIG_PATH,
    DEFAULT_RECURSIVE_CHUNKING_CONFIG_PATH,
    sha256_text,
)
from app.chunking.semantic_chunker import DEFAULT_SEMANTIC_CHUNKING_CONFIG_PATH
from app.chunking.strategy_registry import build_chunking_strategy_registry
from app.embeddings.embedding_contracts import (
    EMBEDDING_PROVIDER_STATUS_CONFIGURED,
    EmbeddingError,
    EmbeddingValidationError,
    validate_numeric_vector,
)
from app.embeddings.fastembed_provider import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_CPU_THREADS,
    DEFAULT_EMBEDDING_CACHE_DB_PATH,
    DEFAULT_EXPECTED_DIMENSION,
    DEFAULT_FASTEMBED_CACHE_DIR,
    DEFAULT_FASTEMBED_MODEL_ID,
    OVERSIZED_POLICY_WEIGHTED_WINDOW_POOL,
    PURPOSE_PASSAGE,
    FastEmbedProvider,
    get_process_memory_metrics,
)
from app.ingestion.document_validator import (
    DEFAULT_CHUNK_SIZE,
    PathSecurityError,
    _atomic_write_json,
    _is_link_or_reparse_point,
    calculate_sha256,
)
from app.preprocessing.pipeline_validator import (
    _configure_utf8_streams,
    _resolve_inside_workspace,
    _resolve_workspace_root,
    _safe_rel_posix,
    _utc_now_iso,
)

EMBEDDING_ARTIFACT_SCHEMA_VERSION = "1.0.0"
EMBEDDING_ARTIFACT_VERIFIED = "EMBEDDING_ARTIFACTS_VERIFIED"
EMBEDDING_ARTIFACT_NOT_READY = "EMBEDDING_ARTIFACTS_NOT_READY"
DEFAULT_APPROVED_EMBEDDINGS_DIR = Path("data") / "processed" / "embeddings"


def _resolve_safe_embedding_outputs(
    embeddings_jsonl_path: Path,
    manifest_json_path: Path,
    *,
    approved_embeddings_dir: Path | None,
    workspace_resolved: Path,
    overwrite: bool,
) -> tuple[Path, Path]:
    approved_raw = (
        workspace_resolved / DEFAULT_APPROVED_EMBEDDINGS_DIR
        if approved_embeddings_dir is None
        else Path(approved_embeddings_dir)
    )
    approved_res = _resolve_inside_workspace(
        approved_raw, workspace_resolved, label="Approved embeddings directory"
    )
    if _is_link_or_reparse_point(approved_res):
        raise EmbeddingError("Approved embeddings directory cannot be a symlink or reparse point.")

    for forbidden_rel in (Path("data") / "raw", Path("configs"), Path("data") / "processed" / "chunks"):
        fdir = (workspace_resolved / forbidden_rel).resolve(strict=False)
        if approved_res.is_relative_to(fdir) or fdir.is_relative_to(approved_res):
            raise EmbeddingError(f"Embeddings directory cannot overlap '{forbidden_rel}'.")

    res_emb = _resolve_inside_workspace(embeddings_jsonl_path, workspace_resolved, label="Embeddings JSONL")
    res_man = _resolve_inside_workspace(manifest_json_path, workspace_resolved, label="Embedding manifest")
    for lbl, p, ext in (("Embeddings JSONL", res_emb, ".jsonl"), ("Embedding manifest", res_man, ".json")):
        if not p.is_relative_to(approved_res) or p == approved_res:
            raise EmbeddingError(f"{lbl} must reside inside approved embeddings directory.")
        if p.suffix.lower() != ext or _is_link_or_reparse_point(p):
            raise EmbeddingError(f"{lbl} path invalid or unsafe: {p.name}")
        if p.exists() and not overwrite:
            raise FileExistsError(f"{lbl} already exists and overwrite=False: {p.name}")
    return res_emb, res_man


def generate_strategy_embeddings(
    provider: FastEmbedProvider,
    *,
    configuration_id: str,
    configuration_sha256: str,
    chunks_jsonl_path: Path,
    chunking_manifest_path: Path,
    output_subdir: str,
    approved_embeddings_dir: Path | None = None,
    workspace_root: Path | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Generate and persist 384-D passage embeddings sequentially for one verified chunk strategy."""
    started = time.perf_counter()
    workspace_resolved = _resolve_workspace_root(workspace_root)
    if provider.metadata.is_mock or provider.metadata.provider_status != EMBEDDING_PROVIDER_STATUS_CONFIGURED:
        raise EmbeddingError("Task 5 passage embeddings require a real CONFIGURED FastEmbedProvider.")

    res_chunks = _resolve_inside_workspace(chunks_jsonl_path, workspace_resolved, label="Chunks JSONL")
    res_cman = _resolve_inside_workspace(chunking_manifest_path, workspace_resolved, label="Chunking manifest")
    if not res_chunks.is_file() or not res_cman.is_file():
        raise EmbeddingError(f"Missing chunk artifacts for '{configuration_id}'.")

    cman = json.loads(res_cman.read_text(encoding="utf-8"))
    if cman.get("configuration_id") != configuration_id:
        raise EmbeddingError(f"Chunking manifest configuration_id mismatch for '{configuration_id}'.")
    if cman.get("readiness_status") != CHUNKING_ARTIFACT_VERIFIED:
        raise EmbeddingError(f"Chunk collection '{configuration_id}' is not verified.")

    chunks_sha = calculate_sha256(res_chunks, chunk_size=DEFAULT_CHUNK_SIZE)
    cman_sha = calculate_sha256(res_cman, chunk_size=DEFAULT_CHUNK_SIZE)
    chunks_size = res_chunks.stat().st_size

    emb_base = (
        workspace_resolved / DEFAULT_APPROVED_EMBEDDINGS_DIR
        if approved_embeddings_dir is None
        else Path(approved_embeddings_dir)
    )
    emb_target = emb_base / output_subdir / "embeddings.jsonl"
    man_target = emb_base / output_subdir / "embedding_manifest.json"
    res_emb, res_man = _resolve_safe_embedding_outputs(
        emb_target,
        man_target,
        approved_embeddings_dir=approved_embeddings_dir,
        workspace_resolved=workspace_resolved,
        overwrite=overwrite,
    )
    res_emb.parent.mkdir(parents=True, exist_ok=True)

    tmp_emb_path: Path | None = None
    emb_published_fresh = False
    emb_preexisted = res_emb.exists()
    man_preexisted = res_man.exists()
    dim = provider.metadata.embedding_dimension

    try:
        fd, tmp_name = tempfile.mkstemp(
            prefix=".documind_emb_",
            suffix=".jsonl.tmp",
            dir=str(res_emb.parent),
        )
        tmp_emb_path = Path(tmp_name)

        expected_chunks = 0
        embedded_count = 0
        skipped_ws_ids: list[str] = []
        seen_chunk_ids: set[str] = set()
        cache_hits = 0
        cache_misses = 0
        windowed_chunks: list[dict[str, Any]] = []
        max_raw_tokens = 0

        pending_records: list[dict[str, Any]] = []

        def _flush_pending(out_fh: Any) -> None:
            nonlocal embedded_count, cache_hits, cache_misses, max_raw_tokens
            if not pending_records:
                return
            texts = [rec["chunk_text"] for rec in pending_records]
            det = provider.embed_texts_with_details(
                texts,
                purpose=PURPOSE_PASSAGE,
                batch_size=batch_size,
                oversized_text_policy=OVERSIZED_POLICY_WEIGHTED_WINDOW_POOL,
            )
            cache_hits += int(det["cache_hits_in_call"])
            cache_misses += int(det["cache_misses_in_call"])
            vectors = det["response"].vectors
            tok_counts = det["raw_token_counts"]
            win_counts = det["window_counts"]
            ckeys = det["cache_keys"]

            evt_by_sha = {e["text_sha256"]: e for e in det["windowed_events"]}

            for rec, vec, n_tok, n_win, ckey in zip(
                pending_records, vectors, tok_counts, win_counts, ckeys
            ):
                validate_numeric_vector(vec, expected_dimension=dim, vector_label=rec["chunk_id"])
                max_raw_tokens = max(max_raw_tokens, int(n_tok))
                if int(n_win) > 1:
                    evt = evt_by_sha.get(rec["chunk_text_sha256"], {})
                    windowed_chunks.append(
                        {
                            "chunk_id": rec["chunk_id"],
                            "raw_token_count": int(n_tok),
                            "window_count": int(n_win),
                            "window_token_counts": evt.get("window_token_counts", []),
                        }
                    )
                emb_row = {
                    "chunk_id": rec["chunk_id"],
                    "configuration_id": configuration_id,
                    "document_id": rec["document_id"],
                    "page_id": rec["page_id"],
                    "chunk_text_sha256": rec["chunk_text_sha256"],
                    "embedding_dimension": dim,
                    "raw_token_count": int(n_tok),
                    "window_count": int(n_win),
                    "cache_key": ckey,
                    "vector": list(vec),
                }
                out_fh.write(json.dumps(emb_row, separators=(",", ":"), ensure_ascii=False) + "\n")
                embedded_count += 1
            pending_records.clear()

        with open(fd, "w", encoding="utf-8", newline="\n") as out_fh:
            with res_chunks.open("r", encoding="utf-8") as in_fh:
                for raw_ln in in_fh:
                    s = raw_ln.strip()
                    if not s:
                        continue
                    rec = json.loads(s)
                    expected_chunks += 1
                    cid = rec["chunk_id"]
                    if cid in seen_chunk_ids:
                        raise EmbeddingValidationError(f"Duplicate chunk_id '{cid}' in '{configuration_id}'.")
                    seen_chunk_ids.add(cid)
                    if rec.get("is_empty_or_whitespace") or not str(rec.get("chunk_text", "")).strip():
                        skipped_ws_ids.append(cid)
                        continue
                    pending_records.append(rec)
                    if len(pending_records) >= batch_size:
                        _flush_pending(out_fh)
                _flush_pending(out_fh)

        if embedded_count + len(skipped_ws_ids) != expected_chunks:
            raise EmbeddingValidationError(
                f"Vector count mismatch for '{configuration_id}': embedded={embedded_count} + "
                f"skipped={len(skipped_ws_ids)} != expected={expected_chunks}."
            )

        tmp_emb_path.replace(res_emb)
        tmp_emb_path = None
        emb_published_fresh = True

        emb_sha = calculate_sha256(res_emb, chunk_size=DEFAULT_CHUNK_SIZE)
        emb_size = res_emb.stat().st_size
        duration = round(time.perf_counter() - started, 6)
        mem_now = get_process_memory_metrics()

        manifest = {
            "embedding_schema_version": EMBEDDING_ARTIFACT_SCHEMA_VERSION,
            "generated_at_utc": _utc_now_iso(),
            "processing_duration_seconds": duration,
            "configuration_id": configuration_id,
            "configuration_sha256": configuration_sha256,
            "purpose": PURPOSE_PASSAGE,
            "oversized_text_policy": OVERSIZED_POLICY_WEIGHTED_WINDOW_POOL,
            "provider_metadata": provider.metadata.to_dict(),
            "inputs": {
                "chunks_jsonl_relative_path": _safe_rel_posix(res_chunks, workspace_resolved),
                "chunks_jsonl_size_bytes": chunks_size,
                "chunks_jsonl_sha256": chunks_sha,
                "chunking_manifest_sha256": cman_sha,
            },
            "counts": {
                "expected_chunk_count": expected_chunks,
                "embedded_vector_count": embedded_count,
                "skipped_whitespace_only_count": len(skipped_ws_ids),
                "skipped_whitespace_only_chunk_ids": skipped_ws_ids,
                "vector_dimension": dim,
                "max_raw_token_count": max_raw_tokens,
                "cache_hits": cache_hits,
                "cache_misses": cache_misses,
                "windowed_oversized_chunks_count": len(windowed_chunks),
            },
            "windowed_oversized_chunks": windowed_chunks,
            "all_vectors_finite_and_valid": True,
            "memory_metrics": mem_now,
            "outputs": {
                "embeddings_jsonl_relative_path": _safe_rel_posix(res_emb, workspace_resolved),
                "embeddings_jsonl_size_bytes": emb_size,
                "embeddings_jsonl_sha256": emb_sha,
            },
            "verification_status": EMBEDDING_ARTIFACT_VERIFIED,
        }
        _atomic_write_json(manifest, res_man)
        man_sha = calculate_sha256(res_man, chunk_size=DEFAULT_CHUNK_SIZE)

        return {
            "configuration_id": configuration_id,
            "embeddings_jsonl_path": res_emb,
            "embeddings_jsonl_sha256": emb_sha,
            "embedding_manifest_path": res_man,
            "embedding_manifest_sha256": man_sha,
            "manifest": manifest,
        }
    except Exception:
        if tmp_emb_path is not None and tmp_emb_path.exists():
            try:
                tmp_emb_path.unlink()
            except OSError:
                pass
        if emb_published_fresh and not emb_preexisted and res_emb.exists():
            try:
                res_emb.unlink()
            except OSError:
                pass
        if not man_preexisted and res_man.exists():
            try:
                res_man.unlink()
            except OSError:
                pass
        raise


def verify_embedding_artifacts(
    *,
    chunks_jsonl_path: Path,
    embeddings_jsonl_path: Path,
    embedding_manifest_path: Path,
    expected_dimension: int = DEFAULT_EXPECTED_DIMENSION,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Independently verify 1:1 chunk-to-vector association, dimension, finiteness, and hashes."""
    workspace_resolved = _resolve_workspace_root(workspace_root)
    res_chunks = _resolve_inside_workspace(chunks_jsonl_path, workspace_resolved, label="Chunks JSONL")
    res_emb = _resolve_inside_workspace(embeddings_jsonl_path, workspace_resolved, label="Embeddings JSONL")
    res_man = _resolve_inside_workspace(embedding_manifest_path, workspace_resolved, label="Embedding manifest")
    errors: list[str] = []

    for lbl, p in (("Chunks JSONL", res_chunks), ("Embeddings JSONL", res_emb), ("Embedding manifest", res_man)):
        if _is_link_or_reparse_point(p) or not p.is_file():
            errors.append(f"{lbl} missing or unsafe: {p.name}")
    if errors:
        return {"verified": False, "verification_status": EMBEDDING_ARTIFACT_NOT_READY, "errors": errors}

    manifest = json.loads(res_man.read_text(encoding="utf-8"))
    actual_chunks_sha = calculate_sha256(res_chunks, chunk_size=DEFAULT_CHUNK_SIZE)
    actual_emb_sha = calculate_sha256(res_emb, chunk_size=DEFAULT_CHUNK_SIZE)

    if manifest.get("inputs", {}).get("chunks_jsonl_sha256") != actual_chunks_sha:
        errors.append("Embeddings stale relative to chunks.jsonl SHA-256.")
    if manifest.get("outputs", {}).get("embeddings_jsonl_sha256") != actual_emb_sha:
        errors.append("embeddings.jsonl SHA-256 disagrees with manifest.")
    if manifest.get("verification_status") != EMBEDDING_ARTIFACT_VERIFIED:
        errors.append("Manifest does not declare EMBEDDING_ARTIFACTS_VERIFIED.")

    expected_chunks: list[tuple[str, str]] = []
    skipped_ws: set[str] = set()
    with res_chunks.open("r", encoding="utf-8") as cfh:
        for ln in cfh:
            s = ln.strip()
            if not s:
                continue
            rec = json.loads(s)
            if rec.get("is_empty_or_whitespace") or not str(rec.get("chunk_text", "")).strip():
                skipped_ws.add(rec["chunk_id"])
            else:
                expected_chunks.append((rec["chunk_id"], rec["chunk_text_sha256"]))

    actual_vecs = 0
    seen_emb_ids: set[str] = set()
    with res_emb.open("r", encoding="utf-8") as efh:
        for idx, ln in enumerate(efh):
            s = ln.strip()
            if not s:
                continue
            row = json.loads(s)
            cid = row.get("chunk_id")
            if cid in seen_emb_ids:
                errors.append(f"Duplicate chunk_id in embeddings.jsonl: {cid!r}")
                break
            seen_emb_ids.add(cid)
            if idx >= len(expected_chunks) or (cid, row.get("chunk_text_sha256")) != expected_chunks[idx]:
                errors.append(f"Chunk-to-vector association mismatch at index {idx} ({cid!r}).")
                break
            validate_numeric_vector(
                row.get("vector"),
                expected_dimension=expected_dimension,
                vector_label=f"emb[{idx}]",
            )
            actual_vecs += 1

    if actual_vecs != len(expected_chunks):
        errors.append(f"Embedded vector count {actual_vecs} != expected non-whitespace chunks {len(expected_chunks)}.")
    if manifest.get("counts", {}).get("embedded_vector_count") != actual_vecs:
        errors.append("Manifest embedded_vector_count disagrees with streamed embeddings.")

    ok = len(errors) == 0
    return {
        "configuration_id": manifest.get("configuration_id"),
        "verified": ok,
        "verification_status": EMBEDDING_ARTIFACT_VERIFIED if ok else EMBEDDING_ARTIFACT_NOT_READY,
        "expected_chunk_count": len(expected_chunks) + len(skipped_ws),
        "embedded_vector_count": actual_vecs,
        "skipped_whitespace_only_count": len(skipped_ws),
        "embeddings_jsonl_sha256": actual_emb_sha,
        "errors": errors,
    }


def run_all_strategy_embeddings(
    provider: FastEmbedProvider,
    *,
    chunking_config_path: Path = DEFAULT_CHUNKING_CONFIG_PATH,
    recursive_config_path: Path = DEFAULT_RECURSIVE_CHUNKING_CONFIG_PATH,
    semantic_config_path: Path = DEFAULT_SEMANTIC_CHUNKING_CONFIG_PATH,
    chunks_dir: Path | None = None,
    approved_embeddings_dir: Path | None = None,
    workspace_root: Path | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    overwrite: bool = False,
) -> list[dict[str, Any]]:
    """Generate and verify passage embeddings sequentially for all four registered strategies."""
    workspace_resolved = _resolve_workspace_root(workspace_root)
    entries = build_chunking_strategy_registry(
        chunking_config_path=chunking_config_path,
        recursive_config_path=recursive_config_path,
        semantic_config_path=semantic_config_path,
        chunks_dir=chunks_dir,
        workspace_root=workspace_resolved,
    )
    results: list[dict[str, Any]] = []
    for entry in entries:
        jpath = workspace_resolved / entry.chunks_jsonl_path
        mpath = workspace_resolved / entry.chunking_manifest_path
        res = generate_strategy_embeddings(
            provider,
            configuration_id=entry.configuration_id,
            configuration_sha256=entry.configuration_sha256,
            chunks_jsonl_path=jpath,
            chunking_manifest_path=mpath,
            output_subdir=entry.output_subdir,
            approved_embeddings_dir=approved_embeddings_dir,
            workspace_root=workspace_resolved,
            batch_size=batch_size,
            overwrite=overwrite,
        )
        ver = verify_embedding_artifacts(
            chunks_jsonl_path=jpath,
            embeddings_jsonl_path=res["embeddings_jsonl_path"],
            embedding_manifest_path=res["embedding_manifest_path"],
            expected_dimension=provider.metadata.embedding_dimension,
            workspace_root=workspace_resolved,
        )
        if not ver["verified"]:
            raise EmbeddingError(
                f"Post-generation embedding verification failed for {entry.configuration_id}: {ver['errors']}"
            )
        results.append(res)
        gc.collect()
    return results


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_streams()
    parser = argparse.ArgumentParser(
        prog="python -m app.embeddings.embedding_pipeline",
        description="Generate or verify real 384-D passage embeddings for all four strategies.",
    )
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--threads", type=int, default=DEFAULT_CPU_THREADS)
    args = parser.parse_args(argv)

    try:
        workspace_resolved = _resolve_workspace_root(None)
        entries = build_chunking_strategy_registry(workspace_root=workspace_resolved)
        if args.verify_only:
            out = []
            ok = True
            for entry in entries:
                emb_dir = workspace_resolved / DEFAULT_APPROVED_EMBEDDINGS_DIR / entry.output_subdir
                v = verify_embedding_artifacts(
                    chunks_jsonl_path=workspace_resolved / entry.chunks_jsonl_path,
                    embeddings_jsonl_path=emb_dir / "embeddings.jsonl",
                    embedding_manifest_path=emb_dir / "embedding_manifest.json",
                    workspace_root=workspace_resolved,
                )
                out.append(v)
                ok = ok and v["verified"]
            print(json.dumps({"verified": ok, "results": out}, indent=2, ensure_ascii=False))
            return 0 if ok else 1

        provider = FastEmbedProvider(
            model_id=DEFAULT_FASTEMBED_MODEL_ID,
            cache_dir=DEFAULT_FASTEMBED_CACHE_DIR,
            cache_db_path=DEFAULT_EMBEDDING_CACHE_DB_PATH,
            threads=args.threads,
            batch_size=args.batch_size,
            local_files_only=args.local_files_only,
            default_purpose=PURPOSE_PASSAGE,
            oversized_text_policy=OVERSIZED_POLICY_WEIGHTED_WINDOW_POOL,
        )
        try:
            runs = run_all_strategy_embeddings(
                provider,
                batch_size=args.batch_size,
                overwrite=args.overwrite,
            )
            cache_stats = provider.cache_stats
        finally:
            provider.close()

        summary = {
            "verification_status": EMBEDDING_ARTIFACT_VERIFIED,
            "cache_stats": cache_stats,
            "runs": [
                {
                    "configuration_id": r["configuration_id"],
                    "counts": r["manifest"]["counts"],
                    "embeddings_jsonl_sha256": r["embeddings_jsonl_sha256"],
                    "embedding_manifest_sha256": r["embedding_manifest_sha256"],
                    "duration_seconds": r["manifest"]["processing_duration_seconds"],
                    "memory_metrics": r["manifest"]["memory_metrics"],
                }
                for r in runs
            ],
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0
    except (EmbeddingError, PathSecurityError, FileExistsError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


__all__ = [
    "DEFAULT_APPROVED_EMBEDDINGS_DIR",
    "EMBEDDING_ARTIFACT_NOT_READY",
    "EMBEDDING_ARTIFACT_SCHEMA_VERSION",
    "EMBEDDING_ARTIFACT_VERIFIED",
    "generate_strategy_embeddings",
    "main",
    "run_all_strategy_embeddings",
    "verify_embedding_artifacts",
]

if __name__ == "__main__":
    raise SystemExit(main())
