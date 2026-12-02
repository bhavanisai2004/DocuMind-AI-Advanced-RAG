"""Automated unit and regression tests for DocuMind AI document validation (M01 + M01-FIX-01)."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import stat
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app.ingestion.document_validator import (
    BASELINE_SCHEMA_VERSION,
    BaselineWriteError,
    MANIFEST_SCHEMA_VERSION,
    ManifestWriteError,
    PathSecurityError,
    build_manifest,
    calculate_sha256,
    check_pdf_end_marker,
    check_pdf_header,
    create_frozen_baseline,
    discover_pdf_files,
    generate_document_id,
    main as validator_main,
    resolve_safe_baseline_output_path,
    resolve_safe_path,
    validate_frozen_baseline_schema,
    validate_single_document,
    verify_against_frozen_baseline,
    write_manifest,
)

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
TESTS_DIR = WORKSPACE_ROOT / "tests"


def _make_synthetic_pdf(body: bytes = b"DocuMind synthetic PDF body") -> bytes:
    """Build minimal synthetic bytes containing PDF header and %%EOF marker."""
    return b"%PDF-1.7\n% " + body + b"\n%%EOF\n"


class TestDocumentValidator(unittest.TestCase):
    """Tests covering hashing, structural checks, duplicates, IDs, safety, and baselines."""

    def setUp(self) -> None:
        self.temp_root = Path(
            tempfile.mkdtemp(prefix="_tmp_validator_", dir=str(TESTS_DIR))
        )
        self.raw_dir = self.temp_root / "raw"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir = self.temp_root / "processed"
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.outside_dir = self.temp_root / "outside"
        self.outside_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_root, ignore_errors=False)

    def _write_fixture(self, directory: Path, name: str, content: bytes) -> Path:
        path = directory / name
        path.write_bytes(content)
        return path

    def _write_manifest_in_temp(
        self, manifest: dict, filename: str = "document_manifest.json"
    ) -> Path:
        out_path = self.processed_dir / filename
        return write_manifest(
            manifest,
            output_path=out_path,
            approved_output_dir=self.processed_dir,
            workspace_root=self.temp_root,
            raw_dir=self.raw_dir,
        )

    # ------------------------------------------------------------------
    # Original 15 M01 Tests
    # ------------------------------------------------------------------

    def test_01_sha256_matches_known_hash_and_streams_multi_chunk(self) -> None:
        sample_path = self._write_fixture(self.raw_dir, "known.pdf", b"hello world")
        expected_known = (
            "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9"
        )
        actual_known = calculate_sha256(sample_path)
        self.assertEqual(actual_known, expected_known)
        self.assertEqual(len(actual_known), 64)

        large_payload = _make_synthetic_pdf(b"A" * 150000)
        large_path = self._write_fixture(self.raw_dir, "large.pdf", large_payload)
        self.assertEqual(
            calculate_sha256(large_path),
            hashlib.sha256(large_payload).hexdigest(),
        )

    def test_02_sha256_is_deterministic_across_repeated_calls(self) -> None:
        pdf_path = self._write_fixture(
            self.raw_dir, "repeat.pdf", _make_synthetic_pdf(b"deterministic")
        )
        self.assertEqual(calculate_sha256(pdf_path), calculate_sha256(pdf_path))

    def test_03_sha256_changes_when_file_content_changes(self) -> None:
        pdf_path = self._write_fixture(
            self.raw_dir, "mutable.pdf", _make_synthetic_pdf(b"version 1")
        )
        hash_v1 = calculate_sha256(pdf_path)
        pdf_path.write_bytes(_make_synthetic_pdf(b"version 2"))
        hash_v2 = calculate_sha256(pdf_path)
        self.assertNotEqual(hash_v1, hash_v2)

    def test_04_valid_preliminary_pdf_header_detection(self) -> None:
        pdf_path = self._write_fixture(
            self.raw_dir, "valid.pdf", _make_synthetic_pdf(b"header ok")
        )
        self.assertTrue(check_pdf_header(pdf_path))
        record = validate_single_document(
            pdf_path, approved_dir=self.raw_dir, workspace_root=self.temp_root
        )
        self.assertTrue(record["pdf_header_valid"])
        self.assertTrue(record["pdf_end_marker_found"])
        self.assertEqual(record["validation_status"], "PASSED_PRELIMINARY")

    def test_05_invalid_pdf_header_detection(self) -> None:
        bad_path = self._write_fixture(
            self.raw_dir, "bad_header.pdf", b"NOT_A_PDF_HEADER\n%%EOF\n"
        )
        self.assertFalse(check_pdf_header(bad_path))
        record = validate_single_document(
            bad_path, approved_dir=self.raw_dir, workspace_root=self.temp_root
        )
        self.assertFalse(record["pdf_header_valid"])
        self.assertEqual(record["validation_status"], "FAILED_PRELIMINARY")
        self.assertTrue(any("header" in err.lower() for err in record["errors"]))

    def test_06_missing_pdf_end_marker_detection(self) -> None:
        truncated_path = self._write_fixture(
            self.raw_dir, "no_eof.pdf", b"%PDF-1.7\n1 0 obj\n<<>>\nendobj\n"
        )
        self.assertTrue(check_pdf_header(truncated_path))
        self.assertFalse(check_pdf_end_marker(truncated_path))
        record = validate_single_document(
            truncated_path, approved_dir=self.raw_dir, workspace_root=self.temp_root
        )
        self.assertFalse(record["pdf_end_marker_found"])
        self.assertEqual(record["validation_status"], "WARNING_PRELIMINARY")
        self.assertTrue(any("%%EOF" in warn for warn in record["warnings"]))

        manifest = build_manifest(self.raw_dir, workspace_root=self.temp_root)
        self.assertFalse(manifest["corpus_preliminary_ready"])

    def test_07_empty_file_detection(self) -> None:
        empty_path = self._write_fixture(self.raw_dir, "empty.pdf", b"")
        self.assertFalse(check_pdf_header(empty_path))
        self.assertFalse(check_pdf_end_marker(empty_path))
        record = validate_single_document(
            empty_path, approved_dir=self.raw_dir, workspace_root=self.temp_root
        )
        self.assertEqual(record["size_bytes"], 0)
        self.assertEqual(record["validation_status"], "FAILED_PRELIMINARY")
        self.assertTrue(any("empty" in err.lower() for err in record["errors"]))

    def test_08_missing_file_handling(self) -> None:
        missing_path = self.raw_dir / "does_not_exist.pdf"
        record = validate_single_document(
            missing_path, approved_dir=self.raw_dir, workspace_root=self.temp_root
        )
        self.assertEqual(record["validation_status"], "FAILED_PRELIMINARY")
        self.assertIsNone(record["sha256"])
        self.assertTrue(any("does not exist" in err.lower() for err in record["errors"]))

        with self.assertRaises(FileNotFoundError):
            discover_pdf_files(self.temp_root / "missing_folder")

    def test_09_unsupported_file_extension_handling(self) -> None:
        txt_path = self._write_fixture(self.raw_dir, "notes.txt", b"plain text")
        record = validate_single_document(
            txt_path, approved_dir=self.raw_dir, workspace_root=self.temp_root
        )
        self.assertEqual(record["validation_status"], "FAILED_PRELIMINARY")
        self.assertTrue(any("extension" in err.lower() for err in record["errors"]))

        manifest = build_manifest(self.raw_dir, workspace_root=self.temp_root)
        self.assertEqual(manifest["unexpected_entries_count"], 1)
        self.assertFalse(manifest["corpus_preliminary_ready"])

    def test_10_exact_duplicate_detection(self) -> None:
        identical_bytes = _make_synthetic_pdf(b"identical payload")
        self._write_fixture(self.raw_dir, "alpha.pdf", identical_bytes)
        self._write_fixture(self.raw_dir, "beta.pdf", identical_bytes)

        manifest = build_manifest(self.raw_dir, workspace_root=self.temp_root)
        self.assertEqual(manifest["document_count"], 2)
        self.assertEqual(manifest["duplicate_count"], 1)
        self.assertFalse(manifest["corpus_preliminary_ready"])

        docs_by_name = {d["filename"]: d for d in manifest["documents"]}
        self.assertEqual(docs_by_name["alpha.pdf"]["duplicate_status"], "UNIQUE")
        self.assertIsNone(docs_by_name["alpha.pdf"]["duplicate_of"])
        self.assertEqual(
            docs_by_name["beta.pdf"]["duplicate_status"], "EXACT_DUPLICATE"
        )
        self.assertEqual(
            docs_by_name["beta.pdf"]["duplicate_of"],
            docs_by_name["alpha.pdf"]["document_id"],
        )

    def test_11_different_document_content_detection(self) -> None:
        self._write_fixture(self.raw_dir, "doc_a.pdf", _make_synthetic_pdf(b"content A"))
        self._write_fixture(self.raw_dir, "doc_b.pdf", _make_synthetic_pdf(b"content B"))

        manifest = build_manifest(self.raw_dir, workspace_root=self.temp_root)
        self.assertEqual(manifest["document_count"], 2)
        self.assertEqual(manifest["duplicate_count"], 0)
        self.assertTrue(manifest["corpus_preliminary_ready"])
        hashes = {d["sha256"] for d in manifest["documents"]}
        self.assertEqual(len(hashes), 2)

    def test_12_stable_document_id_generation(self) -> None:
        self._write_fixture(self.raw_dir, "paper1.pdf", _make_synthetic_pdf(b"v1"))
        manifest_run1 = build_manifest(self.raw_dir, workspace_root=self.temp_root)
        manifest_run2 = build_manifest(self.raw_dir, workspace_root=self.temp_root)

        id1 = manifest_run1["documents"][0]["document_id"]
        id2 = manifest_run2["documents"][0]["document_id"]
        self.assertEqual(id1, id2)

        changed_id = generate_document_id("raw/paper1.pdf", "f" * 64)
        other_path_id = generate_document_id(
            "raw/paper2.pdf", manifest_run1["documents"][0]["sha256"]
        )
        self.assertNotEqual(id1, changed_id)
        self.assertNotEqual(id1, other_path_id)

    def test_13_filenames_with_spaces_and_unicode(self) -> None:
        unicode_name = "ML Glossary_\u00a0Test \u00e9 \u2014 Sample.pdf"
        self._write_fixture(
            self.raw_dir, unicode_name, _make_synthetic_pdf(b"unicode filename")
        )
        manifest = build_manifest(self.raw_dir, workspace_root=self.temp_root)
        self.assertEqual(manifest["document_count"], 1)
        doc = manifest["documents"][0]
        self.assertEqual(doc["filename"], unicode_name)
        self.assertEqual(doc["validation_status"], "PASSED_PRELIMINARY")

        out_path = self._write_manifest_in_temp(manifest, "manifest_unicode.json")
        loaded = json.loads(out_path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["documents"][0]["filename"], unicode_name)

    def test_14_manifest_json_structure_validation(self) -> None:
        self._write_fixture(self.raw_dir, "1706.03762v7.pdf", _make_synthetic_pdf(b"p1"))
        manifest = build_manifest(self.raw_dir, workspace_root=self.temp_root)
        out_path = self._write_manifest_in_temp(manifest, "document_manifest.json")
        loaded = json.loads(out_path.read_text(encoding="utf-8"))

        self.assertEqual(loaded["schema_version"], MANIFEST_SCHEMA_VERSION)
        self.assertEqual(loaded["corpus_directory"], "raw")
        self.assertEqual(loaded["document_count"], 1)
        self.assertIn("documents", loaded)
        self.assertIn("id_collision_count", loaded)
        self.assertIn("benchmark_corpus_ready", loaded)

        required_fields = {
            "document_id",
            "filename",
            "relative_path",
            "title",
            "title_verification_status",
            "document_type",
            "source_url",
            "source_verification_status",
            "size_bytes",
            "sha256",
            "pdf_header_valid",
            "pdf_end_marker_found",
            "duplicate_status",
            "duplicate_of",
            "validation_status",
            "informational_notices",
            "filename_notices",
            "validation_warnings",
            "warnings",
            "errors",
            "license_status",
            "validated_at",
        }
        doc = loaded["documents"][0]
        self.assertTrue(required_fields.issubset(doc.keys()))
        self.assertEqual(doc["relative_path"], "raw/1706.03762v7.pdf")
        self.assertNotIn(":\\", doc["relative_path"])
        self.assertEqual(doc["title_verification_status"], "INFERRED_FROM_FILENAME")
        self.assertEqual(doc["license_status"], "NOT_VERIFIED")

    def test_15_prevent_paths_and_symlinks_escaping_approved_directory(self) -> None:
        outside_pdf = self._write_fixture(
            self.outside_dir, "secret.pdf", _make_synthetic_pdf(b"outside")
        )
        traversal_path = self.raw_dir / ".." / "outside" / "secret.pdf"

        with self.assertRaises(PathSecurityError):
            resolve_safe_path(traversal_path, self.raw_dir)

        record = validate_single_document(
            traversal_path, approved_dir=self.raw_dir, workspace_root=self.temp_root
        )
        self.assertEqual(record["validation_status"], "FAILED_PRELIMINARY")
        self.assertTrue(
            any("outside approved directory" in err.lower() for err in record["errors"])
        )

        symlink_path = self.raw_dir / "escape_link.pdf"
        symlink_created = False
        try:
            os.symlink(outside_pdf, symlink_path)
            symlink_created = True
        except OSError:
            symlink_created = False

        if symlink_created:
            with self.assertRaises(PathSecurityError):
                resolve_safe_path(symlink_path, self.raw_dir)
            discovered = discover_pdf_files(self.raw_dir)
            self.assertNotIn(symlink_path, discovered)
            manifest = build_manifest(self.raw_dir, workspace_root=self.temp_root)
            self.assertEqual(manifest["unexpected_entries_count"], 1)
            self.assertFalse(manifest["corpus_preliminary_ready"])
        else:
            # Windows without Developer Mode may disallow unprivileged symlinks;
            # simulate resolved path pointing outside approved_dir directly.
            fake_link = self._write_fixture(
                self.raw_dir, "simulated_link.pdf", _make_synthetic_pdf(b"placeholder")
            )
            real_resolve = Path.resolve

            def _mock_resolve(path_self: Path, strict: bool = False) -> Path:
                if path_self.name == "simulated_link.pdf":
                    return outside_pdf.resolve(strict=False)
                return real_resolve(path_self, strict=strict)

            with patch.object(Path, "resolve", _mock_resolve):
                with self.assertRaises(PathSecurityError):
                    resolve_safe_path(fake_link, self.raw_dir)
                discovered = discover_pdf_files(self.raw_dir)
                self.assertNotIn(fake_link, discovered)

    # ------------------------------------------------------------------
    # M01-FIX-01 Regression Tests
    # ------------------------------------------------------------------

    def test_16_unreadable_file_permission_error_recorded_without_crashing_corpus(
        self,
    ) -> None:
        self._write_fixture(self.raw_dir, "a_locked.pdf", _make_synthetic_pdf(b"locked"))
        self._write_fixture(self.raw_dir, "b_healthy.pdf", _make_synthetic_pdf(b"healthy"))

        from app.ingestion import document_validator as dv

        real_sha = dv.calculate_sha256

        def _mock_sha(path: Path, chunk_size: int = 65536) -> str:
            if Path(path).name == "a_locked.pdf":
                raise PermissionError(13, "Access denied", str(path))
            return real_sha(path, chunk_size=chunk_size)

        with patch.object(dv, "calculate_sha256", side_effect=_mock_sha):
            manifest = build_manifest(self.raw_dir, workspace_root=self.temp_root)

        self.assertEqual(manifest["document_count"], 2)
        self.assertEqual(manifest["failed_count"], 1)
        self.assertEqual(manifest["passed_preliminary_count"], 1)
        self.assertFalse(manifest["corpus_preliminary_ready"])

        docs = {d["filename"]: d for d in manifest["documents"]}
        locked_rec = docs["a_locked.pdf"]
        self.assertEqual(locked_rec["validation_status"], "FAILED_PRELIMINARY")
        self.assertIsNone(locked_rec["sha256"])
        self.assertTrue(any("PermissionError" in err for err in locked_rec["errors"]))
        # Ensure sensitive machine-specific paths do not leak into recorded errors.
        self.assertFalse(any(":\\" in err for err in locked_rec["errors"]))
        self.assertEqual(docs["b_healthy.pdf"]["validation_status"], "PASSED_PRELIMINARY")

    def test_17_unreadable_header_check_and_directory_error_cli_exit(self) -> None:
        self._write_fixture(self.raw_dir, "header_err.pdf", _make_synthetic_pdf(b"x"))

        from app.ingestion import document_validator as dv

        with patch.object(
            dv, "check_pdf_header", side_effect=OSError(5, "I/O device error")
        ):
            manifest = build_manifest(self.raw_dir, workspace_root=self.temp_root)

        self.assertEqual(manifest["failed_count"], 1)
        self.assertFalse(manifest["corpus_preliminary_ready"])
        self.assertTrue(
            any("OSError" in err for err in manifest["documents"][0]["errors"])
        )

        # Directory-level access failure should yield controlled nonzero exit code 1.
        stderr_buf = io.StringIO()
        with patch.object(
            Path, "iterdir", side_effect=PermissionError(13, "Directory denied")
        ):
            with redirect_stderr(stderr_buf):
                exit_code = validator_main(
                    [
                        "--raw-dir",
                        str(self.raw_dir),
                        "--output",
                        str(self.processed_dir / "manifest.json"),
                        "--approved-output-dir",
                        str(self.processed_dir),
                        "--workspace-root",
                        str(self.temp_root),
                        "--no-baseline",
                    ]
                )
        self.assertEqual(exit_code, 1)
        self.assertIn("PermissionError", stderr_buf.getvalue())
        self.assertNotIn(":\\", stderr_buf.getvalue())

    def test_18_internal_symlink_and_windows_reparse_point_rejected(self) -> None:
        target_pdf = self._write_fixture(
            self.raw_dir, "real_doc.pdf", _make_synthetic_pdf(b"real content")
        )
        internal_link = self.raw_dir / "internal_alias.pdf"
        symlink_created = False
        try:
            os.symlink(target_pdf, internal_link)
            symlink_created = True
        except OSError:
            symlink_created = False

        if symlink_created:
            with self.assertRaises(PathSecurityError):
                resolve_safe_path(internal_link, self.raw_dir)
            discovered = discover_pdf_files(self.raw_dir)
            self.assertNotIn(internal_link, discovered)
            manifest = build_manifest(self.raw_dir, workspace_root=self.temp_root)
            self.assertEqual(manifest["document_count"], 1)
            self.assertEqual(manifest["unexpected_entries_count"], 1)
            self.assertEqual(
                manifest["unexpected_entries"][0]["reason"],
                "SYMBOLIC_LINK_OR_REPARSE_POINT",
            )
            self.assertFalse(manifest["corpus_preliminary_ready"])
        else:
            # Windows without Developer Mode may disallow unprivileged symlinks;
            # simulate both an internal symlink and a Windows junction/reparse point.
            sim_link = self._write_fixture(
                self.raw_dir, "sim_internal_link.pdf", _make_synthetic_pdf(b"alias")
            )
            real_is_symlink = Path.is_symlink

            def _mock_internal_symlink(path_self: Path) -> bool:
                if path_self.name == "sim_internal_link.pdf":
                    return True
                return real_is_symlink(path_self)

            with patch.object(Path, "is_symlink", _mock_internal_symlink):
                with self.assertRaises(PathSecurityError):
                    resolve_safe_path(sim_link, self.raw_dir)
                manifest = build_manifest(self.raw_dir, workspace_root=self.temp_root)
                self.assertEqual(manifest["unexpected_entries_count"], 1)
                self.assertEqual(
                    manifest["unexpected_entries"][0]["reason"],
                    "SYMBOLIC_LINK_OR_REPARSE_POINT",
                )
                self.assertFalse(manifest["corpus_preliminary_ready"])

            # Also verify Windows FILE_ATTRIBUTE_REPARSE_POINT rejection (e.g. junction).
            reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
            real_lstat = Path.lstat

            def _mock_lstat(path_self: Path):
                real_stat = real_lstat(path_self)
                if path_self.name == "sim_internal_link.pdf":
                    return SimpleNamespace(
                        st_mode=real_stat.st_mode,
                        st_file_attributes=reparse_flag,
                    )
                return real_stat

            with patch.object(Path, "lstat", _mock_lstat):
                with self.assertRaises(PathSecurityError):
                    resolve_safe_path(sim_link, self.raw_dir)
                manifest = build_manifest(self.raw_dir, workspace_root=self.temp_root)
                self.assertEqual(
                    manifest["unexpected_entries"][0]["reason"],
                    "SYMBOLIC_LINK_OR_REPARSE_POINT",
                )
                self.assertFalse(manifest["corpus_preliminary_ready"])

        # Also test Python 3.12 Path.is_junction() detection unconditionally.
        if hasattr(Path, "is_junction"):
            junction_target = self._write_fixture(
                self.raw_dir, "sim_junction.pdf", _make_synthetic_pdf(b"junction")
            )
            real_is_junction = Path.is_junction

            def _mock_is_junction(path_self: Path) -> bool:
                if path_self.name == "sim_junction.pdf":
                    return True
                return real_is_junction(path_self)

            with patch.object(Path, "is_junction", _mock_is_junction):
                with self.assertRaises(PathSecurityError):
                    resolve_safe_path(junction_target, self.raw_dir)

    def test_19_document_id_collision_detected_and_marks_corpus_not_ready(
        self,
    ) -> None:
        self._write_fixture(self.raw_dir, "doc1.pdf", _make_synthetic_pdf(b"first"))
        self._write_fixture(self.raw_dir, "doc2.pdf", _make_synthetic_pdf(b"second"))

        from app.ingestion import document_validator as dv

        with patch.object(
            dv, "generate_document_id", return_value="doc_forced_collision_00000000"
        ):
            manifest = build_manifest(self.raw_dir, workspace_root=self.temp_root)

        self.assertEqual(manifest["document_count"], 2)
        self.assertEqual(manifest["id_collision_count"], 1)
        self.assertEqual(len(manifest["id_collisions"]), 1)
        self.assertEqual(manifest["failed_count"], 1)
        self.assertFalse(manifest["corpus_preliminary_ready"])
        self.assertTrue(
            any("collision" in err.lower() for err in manifest["documents"][1]["errors"])
        )

    def test_20_safe_manifest_rejects_raw_pdf_escape_bad_ext_and_unrelated_file(
        self,
    ) -> None:
        raw_pdf = self._write_fixture(
            self.raw_dir, "original.pdf", _make_synthetic_pdf(b"untouched")
        )
        manifest = build_manifest(self.raw_dir, workspace_root=self.temp_root)

        # Reject writing over an original PDF inside data/raw/.
        with self.assertRaises(ManifestWriteError):
            write_manifest(
                manifest,
                output_path=raw_pdf,
                approved_output_dir=self.processed_dir,
                workspace_root=self.temp_root,
                raw_dir=self.raw_dir,
            )

        # Reject escaping the workspace or approved output dir.
        with self.assertRaises(ManifestWriteError):
            write_manifest(
                manifest,
                output_path=self.outside_dir / "escape.json",
                approved_output_dir=self.processed_dir,
                workspace_root=self.temp_root,
                raw_dir=self.raw_dir,
            )
        with self.assertRaises(ManifestWriteError):
            write_manifest(
                manifest,
                output_path=self.temp_root / ".." / "outside.json",
                approved_output_dir=self.processed_dir,
                workspace_root=self.temp_root,
                raw_dir=self.raw_dir,
            )

        # Reject non-.json extension.
        with self.assertRaises(ManifestWriteError):
            write_manifest(
                manifest,
                output_path=self.processed_dir / "manifest.txt",
                approved_output_dir=self.processed_dir,
                workspace_root=self.temp_root,
                raw_dir=self.raw_dir,
            )

        # Reject overwriting an unrelated existing JSON file.
        unrelated = self._write_fixture(
            self.processed_dir, "unrelated.json", b'{"user_notes": "keep me"}\n'
        )
        with self.assertRaises(ManifestWriteError):
            write_manifest(
                manifest,
                output_path=unrelated,
                approved_output_dir=self.processed_dir,
                workspace_root=self.temp_root,
                raw_dir=self.raw_dir,
            )
        self.assertEqual(unrelated.read_text(encoding="utf-8"), '{"user_notes": "keep me"}\n')

    def test_21_safe_manifest_rejects_symlink_or_redirected_output_path(self) -> None:
        self._write_fixture(self.raw_dir, "doc.pdf", _make_synthetic_pdf(b"x"))
        manifest = build_manifest(self.raw_dir, workspace_root=self.temp_root)
        real_target = self._write_fixture(
            self.outside_dir, "redirected.json", b"{}\n"
        )
        link_out = self.processed_dir / "linked_manifest.json"
        symlink_created = False
        try:
            os.symlink(real_target, link_out)
            symlink_created = True
        except OSError:
            symlink_created = False

        if symlink_created:
            with self.assertRaises(ManifestWriteError):
                write_manifest(
                    manifest,
                    output_path=link_out,
                    approved_output_dir=self.processed_dir,
                    workspace_root=self.temp_root,
                    raw_dir=self.raw_dir,
                )
        else:
            # Windows without Developer Mode may disallow unprivileged symlinks;
            # mock symlink flag directly on output path to verify rejection.
            real_is_symlink = Path.is_symlink

            def _mock_out_symlink(path_self: Path) -> bool:
                if path_self.name == "linked_manifest.json":
                    return True
                return real_is_symlink(path_self)

            with patch.object(Path, "is_symlink", _mock_out_symlink):
                with self.assertRaises(ManifestWriteError):
                    write_manifest(
                        manifest,
                        output_path=link_out,
                        approved_output_dir=self.processed_dir,
                        workspace_root=self.temp_root,
                        raw_dir=self.raw_dir,
                    )

    def test_22_atomic_write_and_failure_preserves_previous_manifest(self) -> None:
        self._write_fixture(self.raw_dir, "doc.pdf", _make_synthetic_pdf(b"v1"))
        initial_manifest = build_manifest(self.raw_dir, workspace_root=self.temp_root)
        out_path = self._write_manifest_in_temp(initial_manifest, "document_manifest.json")
        original_bytes = out_path.read_bytes()

        # Simulate atomic replacement failure AND serialization failure;
        # previous manifest and clean directory must persist in both cases.
        updated_manifest = build_manifest(self.raw_dir, workspace_root=self.temp_root)
        with patch("os.replace", side_effect=OSError(5, "Simulated replace failure")):
            with self.assertRaises(OSError):
                self._write_manifest_in_temp(updated_manifest, "document_manifest.json")

        self.assertEqual(out_path.read_bytes(), original_bytes)
        self.assertEqual(list(self.processed_dir.glob("*.tmp")), [])

        with patch("json.dump", side_effect=OSError(28, "Simulated disk write failure")):
            with self.assertRaises(OSError):
                self._write_manifest_in_temp(updated_manifest, "document_manifest.json")

        self.assertEqual(out_path.read_bytes(), original_bytes)
        self.assertEqual(list(self.processed_dir.glob("*.tmp")), [])

    def _build_synthetic_baseline(self, baseline_path: Path) -> dict:
        m = build_manifest(self.raw_dir, workspace_root=self.temp_root)
        m_path = self._write_manifest_in_temp(m, "seed_manifest.json")
        return create_frozen_baseline(
            existing_manifest_path=m_path,
            raw_dir=self.raw_dir,
            output_baseline_path=baseline_path,
            workspace_root=self.temp_root,
        )

    def test_23_frozen_baseline_matches_valid_corpus_and_separates_readiness(
        self,
    ) -> None:
        self._write_fixture(self.raw_dir, "doc1.pdf", _make_synthetic_pdf(b"one"))
        self._write_fixture(self.raw_dir, "doc2.pdf", _make_synthetic_pdf(b"two"))
        baseline_path = self.temp_root / "configs" / "frozen_baseline.json"
        baseline = self._build_synthetic_baseline(baseline_path)

        self.assertEqual(baseline["baseline_schema_version"], BASELINE_SCHEMA_VERSION)
        self.assertEqual(baseline["expected_document_count"], 2)

        manifest = build_manifest(
            self.raw_dir, workspace_root=self.temp_root, baseline_path=baseline_path
        )
        self.assertTrue(manifest["corpus_preliminary_ready"])
        self.assertTrue(manifest["benchmark_corpus_ready"])
        self.assertEqual(
            manifest["benchmark_baseline_verification"]["baseline_status"], "MATCHED"
        )

    def test_24_frozen_baseline_detects_missing_and_unexpected_documents(self) -> None:
        p1 = self._write_fixture(self.raw_dir, "doc1.pdf", _make_synthetic_pdf(b"one"))
        self._write_fixture(self.raw_dir, "doc2.pdf", _make_synthetic_pdf(b"two"))
        baseline_path = self.temp_root / "configs" / "frozen_baseline.json"
        self._build_synthetic_baseline(baseline_path)

        # Remove one expected doc: generic readiness passes, benchmark readiness fails.
        p1.unlink()
        manifest_missing = build_manifest(
            self.raw_dir, workspace_root=self.temp_root, baseline_path=baseline_path
        )
        self.assertTrue(manifest_missing["corpus_preliminary_ready"])
        self.assertFalse(manifest_missing["benchmark_corpus_ready"])
        ver_missing = manifest_missing["benchmark_baseline_verification"]
        self.assertEqual(len(ver_missing["missing_documents"]), 1)
        self.assertEqual(ver_missing["missing_documents"][0]["filename"], "doc1.pdf")

        # Restore doc1 and add an unexpected PDF.
        self._write_fixture(self.raw_dir, "doc1.pdf", _make_synthetic_pdf(b"one"))
        self._write_fixture(self.raw_dir, "extra.pdf", _make_synthetic_pdf(b"extra"))
        manifest_extra = build_manifest(
            self.raw_dir, workspace_root=self.temp_root, baseline_path=baseline_path
        )
        self.assertTrue(manifest_extra["corpus_preliminary_ready"])
        self.assertFalse(manifest_extra["benchmark_corpus_ready"])
        ver_extra = manifest_extra["benchmark_baseline_verification"]
        self.assertEqual(len(ver_extra["unexpected_documents"]), 1)
        self.assertEqual(ver_extra["unexpected_documents"][0]["filename"], "extra.pdf")

    def test_25_frozen_baseline_detects_modified_and_renamed_documents(self) -> None:
        p1 = self._write_fixture(self.raw_dir, "doc1.pdf", _make_synthetic_pdf(b"one"))
        p2 = self._write_fixture(self.raw_dir, "doc2.pdf", _make_synthetic_pdf(b"two"))
        baseline_path = self.temp_root / "configs" / "frozen_baseline.json"
        self._build_synthetic_baseline(baseline_path)

        # Modify doc1 contents.
        p1.write_bytes(_make_synthetic_pdf(b"one MODIFIED"))
        manifest_mod = build_manifest(
            self.raw_dir, workspace_root=self.temp_root, baseline_path=baseline_path
        )
        self.assertFalse(manifest_mod["benchmark_corpus_ready"])
        ver_mod = manifest_mod["benchmark_baseline_verification"]
        self.assertEqual(len(ver_mod["modified_documents"]), 1)
        self.assertEqual(ver_mod["modified_documents"][0]["filename"], "doc1.pdf")

        # Restore doc1, rename doc2 with identical content.
        p1.write_bytes(_make_synthetic_pdf(b"one"))
        p2.rename(self.raw_dir / "doc2_renamed.pdf")
        manifest_ren = build_manifest(
            self.raw_dir, workspace_root=self.temp_root, baseline_path=baseline_path
        )
        self.assertFalse(manifest_ren["benchmark_corpus_ready"])
        ver_ren = manifest_ren["benchmark_baseline_verification"]
        self.assertEqual(len(ver_ren["filename_or_path_changes"]), 1)
        self.assertEqual(
            ver_ren["filename_or_path_changes"][0]["actual_filename"],
            "doc2_renamed.pdf",
        )

    def test_26_frozen_baseline_never_silently_regenerated_and_stops_on_mismatch(
        self,
    ) -> None:
        p1 = self._write_fixture(self.raw_dir, "doc1.pdf", _make_synthetic_pdf(b"one"))
        m = build_manifest(self.raw_dir, workspace_root=self.temp_root)
        m_path = self._write_manifest_in_temp(m, "seed_manifest.json")
        baseline_path = self.temp_root / "configs" / "frozen_baseline.json"
        create_frozen_baseline(
            existing_manifest_path=m_path,
            raw_dir=self.raw_dir,
            output_baseline_path=baseline_path,
            workspace_root=self.temp_root,
        )
        baseline_bytes_before = baseline_path.read_bytes()

        # Modify doc1 and run build_manifest: baseline file must remain unchanged.
        p1.write_bytes(_make_synthetic_pdf(b"tampered"))
        build_manifest(
            self.raw_dir, workspace_root=self.temp_root, baseline_path=baseline_path
        )
        self.assertEqual(baseline_path.read_bytes(), baseline_bytes_before)

        # Attempting to create a new baseline over tampered files or existing file fails.
        with self.assertRaises(FileExistsError):
            create_frozen_baseline(
                existing_manifest_path=m_path,
                raw_dir=self.raw_dir,
                output_baseline_path=baseline_path,
                workspace_root=self.temp_root,
                overwrite=False,
            )
        with self.assertRaises(ValueError):
            create_frozen_baseline(
                existing_manifest_path=m_path,
                raw_dir=self.raw_dir,
                output_baseline_path=self.temp_root / "configs" / "new_baseline.json",
                workspace_root=self.temp_root,
            )

    def test_27_warning_terminology_distinction(self) -> None:
        # Non-blocking U+00A0 filename notice + scope notice should still pass readiness.
        self._write_fixture(
            self.raw_dir,
            "Sample\u00a0Doc.pdf",
            _make_synthetic_pdf(b"clean"),
        )
        manifest_ok = build_manifest(self.raw_dir, workspace_root=self.temp_root)
        doc_ok = manifest_ok["documents"][0]
        self.assertEqual(doc_ok["validation_status"], "PASSED_PRELIMINARY")
        self.assertEqual(len(doc_ok["informational_notices"]), 1)
        self.assertEqual(len(doc_ok["filename_notices"]), 1)
        self.assertEqual(doc_ok["validation_warnings"], [])
        self.assertTrue(manifest_ok["corpus_preliminary_ready"])

        # Blocking validation warning (missing %%EOF) blocks corpus_preliminary_ready.
        self._write_fixture(
            self.raw_dir, "truncated.pdf", b"%PDF-1.7\nno eof marker\n"
        )
        manifest_warn = build_manifest(self.raw_dir, workspace_root=self.temp_root)
        docs = {d["filename"]: d for d in manifest_warn["documents"]}
        self.assertEqual(docs["truncated.pdf"]["validation_status"], "WARNING_PRELIMINARY")
        self.assertEqual(len(docs["truncated.pdf"]["validation_warnings"]), 1)
        self.assertFalse(manifest_warn["corpus_preliminary_ready"])

    # ------------------------------------------------------------------
    # M01-FIX-02 Regression Tests
    # ------------------------------------------------------------------

    def test_28_baseline_writer_rejects_pdf_unrelated_file_and_existing_baseline(
        self,
    ) -> None:
        raw_pdf = self._write_fixture(
            self.raw_dir, "doc1.pdf", _make_synthetic_pdf(b"one")
        )
        raw_pdf_bytes = raw_pdf.read_bytes()
        m = build_manifest(self.raw_dir, workspace_root=self.temp_root)
        m_path = self._write_manifest_in_temp(m, "seed_manifest.json")
        configs_dir = self.temp_root / "configs"
        configs_dir.mkdir(parents=True, exist_ok=True)

        # Cannot overwrite a synthetic PDF (even when overwrite=True).
        with self.assertRaises(BaselineWriteError):
            create_frozen_baseline(
                existing_manifest_path=m_path,
                raw_dir=self.raw_dir,
                output_baseline_path=raw_pdf,
                workspace_root=self.temp_root,
                overwrite=True,
            )
        self.assertEqual(raw_pdf.read_bytes(), raw_pdf_bytes)

        # Cannot overwrite an unrelated JSON file inside configs/, even with overwrite=True.
        unrelated = self._write_fixture(
            configs_dir, "unrelated.json", b'{"app_setting": true}\n'
        )
        with self.assertRaises(BaselineWriteError):
            create_frozen_baseline(
                existing_manifest_path=m_path,
                raw_dir=self.raw_dir,
                output_baseline_path=unrelated,
                workspace_root=self.temp_root,
                overwrite=True,
            )
        self.assertEqual(
            unrelated.read_text(encoding="utf-8"), '{"app_setting": true}\n'
        )

        # Cannot accidentally overwrite an existing frozen baseline when overwrite=False.
        baseline_path = configs_dir / "frozen_baseline.json"
        create_frozen_baseline(
            existing_manifest_path=m_path,
            raw_dir=self.raw_dir,
            output_baseline_path=baseline_path,
            workspace_root=self.temp_root,
        )
        baseline_bytes = baseline_path.read_bytes()
        with self.assertRaises(FileExistsError):
            create_frozen_baseline(
                existing_manifest_path=m_path,
                raw_dir=self.raw_dir,
                output_baseline_path=baseline_path,
                workspace_root=self.temp_root,
            )
        self.assertEqual(baseline_path.read_bytes(), baseline_bytes)

    def test_29_baseline_writer_rejects_raw_dir_escape_bad_ext_and_symlinks(
        self,
    ) -> None:
        self._write_fixture(self.raw_dir, "doc1.pdf", _make_synthetic_pdf(b"one"))
        m = build_manifest(self.raw_dir, workspace_root=self.temp_root)
        m_path = self._write_manifest_in_temp(m, "seed_manifest.json")
        configs_dir = self.temp_root / "configs"
        configs_dir.mkdir(parents=True, exist_ok=True)

        # Reject .json inside data/raw/, outside workspace, outside configs/, or non-.json.
        unsafe_targets = [
            self.raw_dir / "baseline.json",
            self.outside_dir / "escape_baseline.json",
            self.temp_root / ".." / "escape_baseline.json",
            self.processed_dir / "wrong_dir_baseline.json",
            configs_dir / "baseline.txt",
        ]
        for bad_target in unsafe_targets:
            with self.assertRaises(BaselineWriteError):
                create_frozen_baseline(
                    existing_manifest_path=m_path,
                    raw_dir=self.raw_dir,
                    output_baseline_path=bad_target,
                    workspace_root=self.temp_root,
                )

        # Reject symlink/junction redirections on baseline destination.
        redirect_target = self._write_fixture(
            self.outside_dir, "redirect.json", b"{}\n"
        )
        link_baseline = configs_dir / "linked_baseline.json"
        symlink_created = False
        try:
            os.symlink(redirect_target, link_baseline)
            symlink_created = True
        except OSError:
            symlink_created = False

        if symlink_created:
            with self.assertRaises(BaselineWriteError):
                resolve_safe_baseline_output_path(
                    link_baseline,
                    workspace_root=self.temp_root,
                    raw_dir=self.raw_dir,
                )
        else:
            # Windows without Developer Mode may disallow unprivileged symlinks;
            # mock is_symlink and is_junction to verify rejection.
            real_is_symlink = Path.is_symlink

            def _mock_symlink(path_self: Path) -> bool:
                if path_self.name == "linked_baseline.json":
                    return True
                return real_is_symlink(path_self)

            with patch.object(Path, "is_symlink", _mock_symlink):
                with self.assertRaises(BaselineWriteError):
                    resolve_safe_baseline_output_path(
                        link_baseline,
                        workspace_root=self.temp_root,
                        raw_dir=self.raw_dir,
                    )

        # Explicitly authorized workspace-local temp directory succeeds.
        custom_dir = self.temp_root / "authorized_baselines"
        created = create_frozen_baseline(
            existing_manifest_path=m_path,
            raw_dir=self.raw_dir,
            output_baseline_path=custom_dir / "custom_baseline.json",
            workspace_root=self.temp_root,
            approved_baseline_dir=custom_dir,
        )
        self.assertTrue((custom_dir / "custom_baseline.json").is_file())
        self.assertEqual(created["expected_document_count"], 1)

    def test_30_baseline_atomic_write_and_failure_cleanup(self) -> None:
        self._write_fixture(self.raw_dir, "doc1.pdf", _make_synthetic_pdf(b"one"))
        m = build_manifest(self.raw_dir, workspace_root=self.temp_root)
        m_path = self._write_manifest_in_temp(m, "seed_manifest.json")
        configs_dir = self.temp_root / "configs"
        configs_dir.mkdir(parents=True, exist_ok=True)
        baseline_path = configs_dir / "frozen_baseline.json"

        # Failure during temp serialization cleans up .tmp and does not create target.
        with patch("json.dump", side_effect=OSError(28, "Simulated write error")):
            with self.assertRaises(OSError):
                create_frozen_baseline(
                    existing_manifest_path=m_path,
                    raw_dir=self.raw_dir,
                    output_baseline_path=baseline_path,
                    workspace_root=self.temp_root,
                )
        self.assertFalse(baseline_path.exists())
        self.assertEqual(list(configs_dir.glob("*.tmp")), [])

        # Write initial valid baseline, then fail os.replace with overwrite=True:
        # previous baseline bytes stay intact and zero .tmp files remain.
        create_frozen_baseline(
            existing_manifest_path=m_path,
            raw_dir=self.raw_dir,
            output_baseline_path=baseline_path,
            workspace_root=self.temp_root,
        )
        original_bytes = baseline_path.read_bytes()
        with patch("os.replace", side_effect=OSError(5, "Simulated replace error")):
            with self.assertRaises(OSError):
                create_frozen_baseline(
                    existing_manifest_path=m_path,
                    raw_dir=self.raw_dir,
                    output_baseline_path=baseline_path,
                    workspace_root=self.temp_root,
                    overwrite=True,
                )
        self.assertEqual(baseline_path.read_bytes(), original_bytes)
        self.assertEqual(list(configs_dir.glob("*.tmp")), [])

    def _valid_baseline_dict(self) -> dict:
        return {
            "baseline_schema_version": BASELINE_SCHEMA_VERSION,
            "baseline_name": "synthetic_corpus",
            "frozen_at": "2026-11-25T00:00:00+00:00",
            "corpus_directory": "raw",
            "expected_document_count": 2,
            "expected_total_size_bytes": 300,
            "documents": [
                {
                    "document_id": "doc_one_11111111",
                    "filename": "one.pdf",
                    "relative_path": "raw/one.pdf",
                    "size_bytes": 100,
                    "sha256": "a" * 64,
                },
                {
                    "document_id": "doc_two_22222222",
                    "filename": "two.pdf",
                    "relative_path": "raw/two.pdf",
                    "size_bytes": 200,
                    "sha256": "b" * 64,
                },
            ],
        }

    def _verify_baseline_payload(self, payload: object, manifest: dict) -> dict:
        configs_dir = self.temp_root / "configs"
        configs_dir.mkdir(parents=True, exist_ok=True)
        b_path = configs_dir / "test_baseline.json"
        b_path.write_text(json.dumps(payload), encoding="utf-8")
        return verify_against_frozen_baseline(manifest, b_path)

    def test_31_baseline_schema_rejects_unsupported_version_and_missing_fields(
        self,
    ) -> None:
        self._write_fixture(self.raw_dir, "one.pdf", _make_synthetic_pdf(b"one"))
        manifest = build_manifest(self.raw_dir, workspace_root=self.temp_root)

        bad_payloads: list[object] = [
            ["not", "a", "dict"],
            {**self._valid_baseline_dict(), "baseline_schema_version": "9.9.9"},
            {**self._valid_baseline_dict(), "baseline_schema_version": 1},
            {
                k: v
                for k, v in self._valid_baseline_dict().items()
                if k != "expected_total_size_bytes"
            },
            {**self._valid_baseline_dict(), "documents": []},
        ]
        for payload in bad_payloads:
            result = self._verify_baseline_payload(payload, manifest)
            self.assertFalse(result["baseline_valid"])
            self.assertFalse(result["benchmark_corpus_ready"])
            self.assertEqual(result["baseline_status"], "BASELINE_INVALID_SCHEMA")
            self.assertTrue(len(result["errors"]) > 0)

    def test_32_baseline_schema_rejects_malformed_records_and_bad_types(
        self,
    ) -> None:
        self._write_fixture(self.raw_dir, "one.pdf", _make_synthetic_pdf(b"one"))
        manifest = build_manifest(self.raw_dir, workspace_root=self.temp_root)

        # 1. Non-dict record
        p_nondict = self._valid_baseline_dict()
        p_nondict["documents"] = ["bad_record"]
        p_nondict["expected_document_count"] = 1
        self.assertFalse(
            self._verify_baseline_payload(p_nondict, manifest)["baseline_valid"]
        )

        # 2. Missing required record field, empty ID, bool size, zero size, bad paths
        mutations = [
            {"document_id": "   "},
            {"filename": "sub/one.pdf"},
            {"relative_path": "C:\\raw\\one.pdf"},
            {"relative_path": "../raw/one.pdf"},
            {"relative_path": "/raw/one.pdf"},
            {"relative_path": "raw/other.pdf"},
            {"size_bytes": True},
            {"size_bytes": 0},
            {"size_bytes": -5},
        ]
        for patch_fields in mutations:
            payload = self._valid_baseline_dict()
            payload["documents"][0].update(patch_fields)
            result = self._verify_baseline_payload(payload, manifest)
            self.assertFalse(result["baseline_valid"], f"Expected invalid for {patch_fields}")
            self.assertFalse(result["benchmark_corpus_ready"])

        # Missing required key inside a document record
        payload_missing_key = self._valid_baseline_dict()
        del payload_missing_key["documents"][0]["sha256"]
        res_missing = self._verify_baseline_payload(payload_missing_key, manifest)
        self.assertFalse(res_missing["baseline_valid"])
        self.assertFalse(res_missing["benchmark_corpus_ready"])

    def test_33_baseline_schema_rejects_invalid_hashes_and_duplicates(self) -> None:
        self._write_fixture(self.raw_dir, "one.pdf", _make_synthetic_pdf(b"one"))
        manifest = build_manifest(self.raw_dir, workspace_root=self.temp_root)

        # Invalid SHA-256 formats (63 chars, 65 chars, non-hex, non-string)
        for bad_hash in ("a" * 63, "a" * 65, "g" * 64, 12345):
            payload = self._valid_baseline_dict()
            payload["documents"][0]["sha256"] = bad_hash
            res = self._verify_baseline_payload(payload, manifest)
            self.assertFalse(res["baseline_valid"])
            self.assertFalse(res["benchmark_corpus_ready"])

        # Duplicate document_id, filename, relative_path, and sha256
        dup_cases = [
            {"document_id": "doc_one_11111111"},
            {"filename": "one.pdf"},
            {"relative_path": "raw/one.pdf"},
            {"sha256": "A" * 64},
        ]
        for dup_patch in dup_cases:
            payload = self._valid_baseline_dict()
            payload["documents"][1].update(dup_patch)
            res = self._verify_baseline_payload(payload, manifest)
            self.assertFalse(res["baseline_valid"], f"Expected duplicate failure for {dup_patch}")
            self.assertFalse(res["benchmark_corpus_ready"])

    def test_34_baseline_schema_rejects_inconsistent_summary_counts_and_sizes(
        self,
    ) -> None:
        self._write_fixture(self.raw_dir, "one.pdf", _make_synthetic_pdf(b"one"))
        manifest = build_manifest(self.raw_dir, workspace_root=self.temp_root)

        # Count mismatch
        p_count = self._valid_baseline_dict()
        p_count["expected_document_count"] = 5
        self.assertNotEqual(validate_frozen_baseline_schema(p_count), [])
        res_count = self._verify_baseline_payload(p_count, manifest)
        self.assertFalse(res_count["baseline_valid"])
        self.assertFalse(res_count["benchmark_corpus_ready"])

        # Total size mismatch
        p_size = self._valid_baseline_dict()
        p_size["expected_total_size_bytes"] = 999
        self.assertNotEqual(validate_frozen_baseline_schema(p_size), [])
        res_size = self._verify_baseline_payload(p_size, manifest)
        self.assertFalse(res_size["baseline_valid"])
        self.assertFalse(res_size["benchmark_corpus_ready"])

        # Bool used for summary count must fail
        p_bool = self._valid_baseline_dict()
        p_bool["expected_document_count"] = True
        self.assertFalse(self._verify_baseline_payload(p_bool, manifest)["baseline_valid"])


if __name__ == "__main__":
    unittest.main()
