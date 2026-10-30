#!/usr/bin/env python3
"""Focused temporary-directory tests for write_compile_manifest.py."""
import hashlib
from contextlib import redirect_stderr
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from write_compile_manifest import MANIFEST_NAME, build_manifest, main


class CompileManifestChecks(unittest.TestCase):
    def test_deterministic_hash_and_manifest_self_exclusion(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            sample = root / "benchmark.log"
            sample.write_text("run 1\n", encoding="utf-8")
            (root / MANIFEST_NAME).write_text("old manifest", encoding="utf-8")
            first = build_manifest(root, "completed")
            second = build_manifest(root, "completed")
            self.assertEqual(first, second)
            self.assertEqual([entry["path"] for entry in first["files"]], ["benchmark.log"])
            self.assertEqual(first["files"][0]["sha256"], hashlib.sha256(b"run 1\n").hexdigest())
            sample.write_text("run 2\n", encoding="utf-8")
            third = build_manifest(root, "completed")
            self.assertNotEqual(first["files"][0]["sha256"], third["files"][0]["sha256"])
            self.assertNotIn(MANIFEST_NAME, [entry["path"] for entry in third["files"]])

    def test_top_metadata_and_failed_incomplete_run_are_valid(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "commit.txt").write_text("abc123\n", encoding="utf-8")
            (root / "configuration.txt").write_text("scope=compile-mlp\nmode=default\n", encoding="utf-8")
            failed = build_manifest(root, "failed")
            self.assertEqual(failed["git_commit"], "abc123")
            self.assertEqual(failed["configuration_lines"], ["scope=compile-mlp", "mode=default"])
            self.assertEqual(failed["declared_status"], "failed")
            self.assertIn("does not certify correctness", failed["status_semantics"])
            self.assertEqual([e["path"] for e in failed["files"]], ["commit.txt", "configuration.txt"])
        with tempfile.TemporaryDirectory() as temp:
            missing = build_manifest(temp, "failed")
            self.assertIsNone(missing["git_commit"])
            self.assertIsNone(missing["configuration_lines"])
            self.assertEqual(missing["files"], [])

    def test_cache_policy_and_sorted_inventory(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "cache" / "sub").mkdir(parents=True)
            (root / "cache" / "sub" / "wrapper.py").write_text("compiled source", encoding="utf-8")
            (root / "cache" / "metadata.json").write_text("{}", encoding="utf-8")
            (root / "cache" / "kernel.bin").write_bytes(b"binary")
            (root / "scope.log").write_text("probe", encoding="utf-8")
            default = build_manifest(root, "completed")
            self.assertEqual([e["path"] for e in default["files"]], ["scope.log"])
            self.assertEqual(default["excluded_cache_directories"], ["cache"])
            with_cache = build_manifest(root, "completed", include_cache_source=True)
            self.assertEqual([e["path"] for e in with_cache["files"]],
                             ["cache/metadata.json", "cache/sub/wrapper.py", "scope.log"])
            self.assertTrue(all(e["kind"] == "cache_source" for e in with_cache["files"][:2]))
            self.assertIn("may be shared across stages", with_cache["cache_policy"])

    def test_external_symlinks_are_listed_but_not_followed(self):
        with tempfile.TemporaryDirectory() as temp, tempfile.TemporaryDirectory() as outside:
            root, out = Path(temp), Path(outside)
            secret = out / "secret.log"
            secret.write_text("outside", encoding="utf-8")
            try:
                (root / "external-file").symlink_to(secret)
                (root / "external-dir").symlink_to(out, target_is_directory=True)
                (root / "commit.txt").symlink_to(secret)
                (root / "configuration.txt").symlink_to(secret)
            except (NotImplementedError, OSError) as exc:
                self.skipTest(f"symlinks unavailable: {exc}")
            manifest = build_manifest(root, "failed")
            self.assertEqual(manifest["files"], [])
            self.assertEqual([row["path"] for row in manifest["skipped_entries"]],
                             ["commit.txt", "configuration.txt", "external-dir", "external-file"])
            self.assertTrue(all(row["reason"] == "symlink_not_followed" for row in manifest["skipped_entries"]))
            self.assertIsNone(manifest["git_commit"])
            self.assertIsNone(manifest["configuration_lines"])
            self.assertNotIn("secret.log", json.dumps(manifest))

    def test_cli_rejects_invalid_status_and_writes_selected_root(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                main([str(root), "--status", "maybe"])
            self.assertEqual(cm.exception.code, 2)
            self.assertFalse((root / MANIFEST_NAME).exists())
            self.assertEqual(main([str(root), "--status", "failed"]), 0)
            self.assertTrue((root / MANIFEST_NAME).is_file())
            saved = json.loads((root / MANIFEST_NAME).read_text(encoding="utf-8"))
            self.assertEqual(saved["declared_status"], "failed")
            self.assertNotIn(MANIFEST_NAME, [entry["path"] for entry in saved["files"]])


if __name__ == "__main__":
    unittest.main()
