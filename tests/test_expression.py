"""The expression snapshot, which stores numbers instead of raw JSON."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    HAVE_DEPS = True
except ImportError:  # pragma: no cover
    HAVE_DEPS = False

if HAVE_DEPS:
    from cohort_atlas import expression
    from cohort_atlas.errors import SnapshotError

ROOT = Path(__file__).resolve().parent.parent
REAL = ROOT / "data" / "expression"


def write_snapshot(directory: Path, values=None):
    values = values if values is not None else np.arange(6, dtype=np.float32).reshape(3, 2)
    np.save(directory / expression.MATRIX_NAME, values)
    (directory / expression.GENES_NAME).write_text(json.dumps([1, 2][: values.shape[1]]))
    (directory / expression.SAMPLES_NAME).write_text(
        json.dumps(["MB-1", "MB-2", "MB-3"][: values.shape[0]])
    )
    import hashlib
    manifest = {
        "study": "brca_metabric", "profile": expression.PROFILE_ID,
        "retrieved_utc": "2026-11-14T00:00:00Z", "chunk_size": 200,
        "requested_genes": 2, "present_genes": int(values.shape[1]),
        "samples": int(values.shape[0]), "wire_bytes": 1, "json_bytes": 2,
        "raw_not_retained": "checksummed on arrival and parsed away",
        "matrix": {
            "file": expression.MATRIX_NAME, "dtype": str(values.dtype),
            "shape": list(values.shape),
            "sha256": hashlib.sha256(
                (directory / expression.MATRIX_NAME).read_bytes()
            ).hexdigest(),
        },
        "chunks": [],
    }
    (directory / expression.MANIFEST_NAME).write_text(json.dumps(manifest))
    return manifest


@unittest.skipUnless(HAVE_DEPS, "needs the `baseline` extra")
class TestVerify(unittest.TestCase):
    def test_an_intact_snapshot_loads(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_snapshot(d)
            matrix = expression.load(d)
            self.assertEqual(matrix.values.shape, (3, 2))

    def test_a_changed_matrix_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_snapshot(d)
            np.save(d / expression.MATRIX_NAME, np.zeros((3, 2), dtype=np.float32))
            with self.assertRaises(SnapshotError) as caught:
                expression.verify(d)
            self.assertIn("does not match the manifest", str(caught.exception))

    def test_a_missing_manifest_says_what_to_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SnapshotError) as caught:
                expression.verify(Path(tmp))
            self.assertIn("cohort-atlas expression", str(caught.exception))

    def test_a_shape_that_disagrees_with_the_indexes_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_snapshot(d)
            (d / expression.GENES_NAME).write_text(json.dumps([1, 2, 3]))
            with self.assertRaises(SnapshotError):
                expression.load(d)


@unittest.skipUnless(HAVE_DEPS, "needs the `baseline` extra")
class TestForPatients(unittest.TestCase):
    def test_rows_come_back_in_the_order_asked_for(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_snapshot(d)
            matrix = expression.load(d)
            rows = matrix.for_patients(["MB-3", "MB-1"])
            self.assertEqual(list(rows[0]), [4.0, 5.0])
            self.assertEqual(list(rows[1]), [0.0, 1.0])

    def test_a_patient_without_expression_stops_the_join(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_snapshot(d)
            matrix = expression.load(d)
            with self.assertRaises(SnapshotError) as caught:
                matrix.for_patients(["MB-1", "GHOST"])
            self.assertIn("upstream assumption has broken", str(caught.exception))


@unittest.skipUnless(HAVE_DEPS and REAL.exists(), "needs the fetched matrix")
class TestTheRealSnapshot(unittest.TestCase):
    def test_it_is_the_shape_the_manifest_claims(self):
        manifest = expression.read_manifest(REAL)
        matrix = expression.load(REAL)
        self.assertEqual(list(matrix.values.shape), manifest["matrix"]["shape"])
        self.assertEqual(matrix.values.shape[1], manifest["present_genes"])
        self.assertEqual(matrix.values.shape[0], manifest["samples"])

    def test_the_manifest_admits_the_raw_bytes_were_not_kept(self):
        """A reader must not assume the usual frozen-raw convention held here."""
        manifest = expression.read_manifest(REAL)
        self.assertIn("raw_not_retained", manifest)
        self.assertGreater(manifest["json_bytes"], manifest["wire_bytes"] * 10)

    def test_every_chunk_was_checksummed(self):
        manifest = expression.read_manifest(REAL)
        self.assertTrue(manifest["chunks"])
        self.assertTrue(all(len(c["sha256"]) == 64 for c in manifest["chunks"]))

    def test_no_annotation_filter_was_applied(self):
        """D20: the profile decides the universe, not a gene-type filter."""
        manifest = expression.read_manifest(REAL)
        self.assertGreater(manifest["requested_genes"], manifest["present_genes"])


if __name__ == "__main__":
    unittest.main()
