"""The frozen snapshot, and the checksum that stops a changed byte."""

import json
import tempfile
import unittest
from pathlib import Path

from cohort_atlas import snapshot
from cohort_atlas.errors import SnapshotError


class TestVerify(unittest.TestCase):
    def _write(self, directory: Path, payload: bytes = b'[{"a": 1}]') -> dict:
        (directory / "study.json").write_bytes(payload)
        manifest = {
            "study": "test",
            "api_base": "https://example.invalid/api",
            "retrieved_utc": "2026-11-14T00:00:00Z",
            "files": {
                "study": {
                    "url": "https://example.invalid/api/studies/test",
                    "what": "test",
                    "bytes": len(payload),
                    "sha256": snapshot._sha256(payload),
                    "records": 1,
                }
            },
        }
        (directory / snapshot.MANIFEST_NAME).write_text(json.dumps(manifest))
        return manifest

    def test_an_intact_snapshot_verifies(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            self._write(directory)
            self.assertEqual(snapshot.verify(directory)["study"], "test")

    def test_one_changed_byte_stops_the_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            self._write(directory)
            (directory / "study.json").write_bytes(b'[{"a": 2}]')
            with self.assertRaises(SnapshotError) as caught:
                snapshot.verify(directory)
            self.assertIn("does not match the manifest", str(caught.exception))

    def test_a_missing_file_stops_the_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            self._write(directory)
            (directory / "study.json").unlink()
            with self.assertRaises(SnapshotError):
                snapshot.verify(directory)

    def test_a_missing_manifest_says_what_to_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SnapshotError) as caught:
                snapshot.verify(Path(tmp))
            self.assertIn("cohort-atlas snapshot", str(caught.exception))

    def test_no_expression_values_are_downloaded(self):
        """M1 needs expression membership, not the matrix. Guard against scope creep."""
        paths = [r.path for r in snapshot.RESOURCES]
        self.assertFalse([p for p in paths if "molecular-data" in p])
        self.assertIn("/sample-lists/brca_metabric_mrna/sample-ids", paths)


if __name__ == "__main__":
    unittest.main()
