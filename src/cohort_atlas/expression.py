"""Fetch the expression matrix, and store it as numbers rather than as JSON.

Decision D19. The matrix is requested in declared chunks with compression on
the wire, because the same data costs 246 bytes per value as JSON and about 8
compressed. That difference decides the design: the whole matrix is roughly
650 MB on the wire and would be nearly 20 GB written out as raw JSON.

So this module departs from the convention M1 set, where raw responses are
frozen untouched. Here the raw bytes are checksummed as they arrive and then
parsed away, and what is stored is a compact float array plus a manifest
recording every chunk's checksum, the gene and sample indexes, and the shape.
Reproducibility survives -- a re-fetch can be compared chunk by chunk -- but
the raw text does not. The manifest says so explicitly rather than leaving a
reader to assume the usual convention held.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .errors import SnapshotError
from .snapshot import API_BASE, STUDY_ID, USER_AGENT

PROFILE_ID = "brca_metabric_mrna"
SAMPLE_LIST_ID = "brca_metabric_mrna"

#: Genes per request. Small enough that one chunk's JSON stays manageable in
#: memory, large enough that the whole matrix takes a few hundred requests.
CHUNK_SIZE = 200

MANIFEST_NAME = "manifest.json"
MATRIX_NAME = "expression.npy"
GENES_NAME = "genes.json"
SAMPLES_NAME = "samples.json"


@dataclass(frozen=True)
class Matrix:
    """Expression as numbers: patients down, genes across."""

    values: np.ndarray          # (n_samples, n_genes) float32
    sample_ids: list[str]
    gene_ids: list[int]

    def for_patients(self, patient_ids: list[str]) -> np.ndarray:
        """Rows for these patients, in the order given. Raises if any is absent."""
        position = {s: i for i, s in enumerate(self.sample_ids)}
        missing = [p for p in patient_ids if p not in position]
        if missing:
            raise SnapshotError(
                f"{len(missing)} cohort patient(s) have no expression row, e.g. "
                f"{missing[:3]}. The model cohort was built to guarantee expression, "
                "so an upstream assumption has broken."
            )
        return self.values[[position[p] for p in patient_ids], :]


def _post(path: str, payload: dict, timeout: float = 300.0) -> tuple[bytes, bytes]:
    """POST and return (raw_wire_bytes, decoded_body). Compression is the point."""
    body = json.dumps(payload).encode()
    request = urllib.request.Request(
        API_BASE + path,
        data=body,
        headers={
            "User-Agent": USER_AGENT,
            "Content-Type": "application/json",
            "Accept-Encoding": "gzip",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if response.status != 200:
                raise SnapshotError(f"HTTP {response.status} for {path}")
            wire = response.read()
            if response.headers.get("Content-Encoding") == "gzip":
                return wire, gzip.decompress(wire)
            return wire, wire
    except urllib.error.URLError as exc:  # pragma: no cover - network failure path
        raise SnapshotError(f"could not retrieve {path}: {exc}") from exc


def all_gene_ids() -> list[int]:
    """Every gene cBioPortal knows, so the PROFILE decides the universe (D20).

    No filtering by annotation: a gene is in because the assay measured it, not
    because of what it is called.
    """
    request = urllib.request.Request(
        API_BASE + "/genes?projection=SUMMARY&pageSize=100000",
        headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"},
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        wire = response.read()
        body = gzip.decompress(wire) if response.headers.get("Content-Encoding") == "gzip" else wire
    return sorted({g["entrezGeneId"] for g in json.loads(body) if g["entrezGeneId"] > 0})


def fetch(directory: Path, chunk_size: int = CHUNK_SIZE, log=print) -> dict:
    """Download the matrix in chunks, checksumming raw bytes before parsing them away."""
    directory.mkdir(parents=True, exist_ok=True)
    requested = all_gene_ids()
    log(f"requesting {len(requested):,} genes in chunks of {chunk_size}")

    sample_order: list[str] | None = None
    sample_index: dict[str, int] = {}
    blocks: list[np.ndarray] = []
    gene_ids: list[int] = []
    chunks: list[dict] = []
    wire_total = json_total = 0

    for start in range(0, len(requested), chunk_size):
        ids = requested[start : start + chunk_size]
        wire, body = _post(
            f"/molecular-profiles/{PROFILE_ID}/molecular-data/fetch?projection=ID",
            {"entrezGeneIds": ids, "sampleListId": SAMPLE_LIST_ID},
        )
        wire_total += len(wire)
        json_total += len(body)
        chunks.append(
            {
                "index": len(chunks),
                "requested": len(ids),
                "wire_bytes": len(wire),
                "sha256": hashlib.sha256(wire).hexdigest(),
            }
        )
        rows = json.loads(body)
        del body

        if sample_order is None:
            sample_order = sorted({r["sampleId"] for r in rows})
            sample_index = {s: i for i, s in enumerate(sample_order)}
            log(f"  {len(sample_order):,} samples carry expression")

        present = sorted({r["entrezGeneId"] for r in rows})
        if present:
            column = {g: i for i, g in enumerate(present)}
            block = np.full((len(sample_order), len(present)), np.nan, dtype=np.float32)
            for row in rows:
                sample = sample_index.get(row["sampleId"])
                if sample is None:
                    continue
                value = row.get("value")
                if value is not None:
                    block[sample, column[row["entrezGeneId"]]] = value
            blocks.append(block)
            gene_ids.extend(present)
        del rows
        if len(chunks) % 25 == 0:
            log(f"  {len(chunks)} chunks, {len(gene_ids):,} genes so far, "
                f"{wire_total / 1e6:.0f} MB on the wire")

    if not blocks:
        raise SnapshotError("the expression fetch returned nothing")

    values = np.hstack(blocks)
    del blocks
    np.save(directory / MATRIX_NAME, values)
    (directory / GENES_NAME).write_text(json.dumps(gene_ids))
    (directory / SAMPLES_NAME).write_text(json.dumps(sample_order))

    manifest = {
        "study": STUDY_ID,
        "profile": PROFILE_ID,
        "sample_list": SAMPLE_LIST_ID,
        "retrieved_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "chunk_size": chunk_size,
        "requested_genes": len(requested),
        "present_genes": len(gene_ids),
        "samples": len(sample_order),
        "wire_bytes": wire_total,
        "json_bytes": json_total,
        "raw_not_retained": (
            f"The raw responses total {json_total / 1e9:.1f} GB of JSON against "
            f"{wire_total / 1e6:.0f} MB on the wire, so they are checksummed on arrival "
            "and parsed away rather than stored. This departs from the convention for "
            "the clinical resources, which are kept verbatim."
        ),
        "matrix": {
            "file": MATRIX_NAME,
            "dtype": str(values.dtype),
            "shape": list(values.shape),
            "sha256": hashlib.sha256((directory / MATRIX_NAME).read_bytes()).hexdigest(),
        },
        "chunks": chunks,
    }
    (directory / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n")
    log(f"stored {values.shape[0]:,} samples x {values.shape[1]:,} genes "
        f"({values.nbytes / 1e6:.0f} MB), {wire_total / 1e6:.0f} MB on the wire")
    return manifest


def read_manifest(directory: Path) -> dict:
    path = directory / MANIFEST_NAME
    if not path.exists():
        raise SnapshotError(
            f"no expression manifest at {path}. Run `cohort-atlas expression` to create one."
        )
    return json.loads(path.read_text())


def verify(directory: Path) -> dict:
    """Check the stored matrix against the manifest that describes it."""
    manifest = read_manifest(directory)
    matrix_path = directory / manifest["matrix"]["file"]
    if not matrix_path.exists():
        raise SnapshotError(f"expression matrix missing: {matrix_path}")
    digest = hashlib.sha256(matrix_path.read_bytes()).hexdigest()
    if digest != manifest["matrix"]["sha256"]:
        raise SnapshotError(
            f"{matrix_path.name} does not match the manifest.\n"
            f"  expected sha256 {manifest['matrix']['sha256']}\n"
            f"  found    sha256 {digest}\n"
            "Re-fetch deliberately rather than editing it."
        )
    return manifest


def load(directory: Path) -> Matrix:
    manifest = verify(directory)
    values = np.load(directory / manifest["matrix"]["file"])
    genes = json.loads((directory / GENES_NAME).read_text())
    samples = json.loads((directory / SAMPLES_NAME).read_text())
    if values.shape != (len(samples), len(genes)):
        raise SnapshotError(
            f"matrix shape {values.shape} does not match "
            f"{len(samples)} samples x {len(genes)} genes"
        )
    return Matrix(values=values, sample_ids=samples, gene_ids=genes)
