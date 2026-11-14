"""Freeze the cBioPortal responses this project reads, and never read them live again.

Decision D7: the snapshot route is the public REST API, with raw responses, a
manifest and a SHA-256 per file. The datahub tarball returns HTTP 403. The API
is in any case the more honest route, because the exact queries are recorded.

Nothing here needs an account or a key. Milestone 1 deliberately does not
download a single expression value: it only needs to know which patients have
expression, which the sample list gives in 20 KB instead of gigabytes.
"""

from __future__ import annotations

import hashlib
import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .errors import SnapshotError

API_BASE = "https://www.cbioportal.org/api"
STUDY_ID = "brca_metabric"
USER_AGENT = "cohort-atlas/0.1 (research snapshot tool)"

#: Page size large enough to take every study in one request. The manifest
#: records the record count so a truncated page shows up as a changed count.
_PAGE = 200_000


@dataclass(frozen=True)
class Resource:
    name: str
    path: str
    what: str


#: Everything M1 reads. Expression VALUES are absent on purpose: M1 fits nothing,
#: so it needs expression membership, not the matrix.
RESOURCES: tuple[Resource, ...] = (
    Resource("study", f"/studies/{STUDY_ID}", "study record, for the release and citation"),
    Resource(
        "patient-clinical",
        f"/studies/{STUDY_ID}/clinical-data?clinicalDataType=PATIENT&projection=SUMMARY&pageSize={_PAGE}",
        "patient attributes: survival, treatment, NPI, acquisition cohort",
    ),
    Resource(
        "sample-clinical",
        f"/studies/{STUDY_ID}/clinical-data?clinicalDataType=SAMPLE&projection=SUMMARY&pageSize={_PAGE}",
        "sample attributes: tumour grade and size, receptor status",
    ),
    Resource(
        "samples",
        f"/studies/{STUDY_ID}/samples?projection=SUMMARY&pageSize={_PAGE}",
        "sample to patient mapping, so the join is explicit rather than assumed",
    ),
    Resource(
        "mrna-sample-ids",
        "/sample-lists/brca_metabric_mrna/sample-ids",
        "which samples carry expression (membership only, no values)",
    ),
    Resource(
        "molecular-profiles",
        f"/studies/{STUDY_ID}/molecular-profiles",
        "available molecular profiles, recorded so a later milestone names one deliberately",
    ),
)

MANIFEST_NAME = "manifest.json"


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _fetch(path: str, timeout: float = 120.0) -> bytes:
    request = urllib.request.Request(API_BASE + path, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if response.status != 200:
                raise SnapshotError(f"HTTP {response.status} for {path}")
            return response.read()
    except urllib.error.URLError as exc:  # pragma: no cover - network failure path
        raise SnapshotError(f"could not retrieve {path}: {exc}") from exc


def freeze(directory: Path) -> dict:
    """Download every resource, write it untouched, and record a manifest.

    Returns the manifest. Raw bytes are never edited: cleaning belongs to the
    eligibility rules, where every change is attributable to a named rule.
    """
    directory.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict] = {}
    for resource in RESOURCES:
        payload = _fetch(resource.path)
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise SnapshotError(f"{resource.name} is not JSON: {exc}") from exc
        (directory / f"{resource.name}.json").write_bytes(payload)
        files[resource.name] = {
            "url": API_BASE + resource.path,
            "what": resource.what,
            "bytes": len(payload),
            "sha256": _sha256(payload),
            "records": len(parsed) if isinstance(parsed, list) else 1,
        }
    manifest = {
        "study": STUDY_ID,
        "api_base": API_BASE,
        "retrieved_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "note": (
            "Frozen cBioPortal responses. No expression values are downloaded: "
            "milestone 1 needs expression membership only."
        ),
        "files": dict(sorted(files.items())),
    }
    (directory / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def read_manifest(directory: Path) -> dict:
    path = directory / MANIFEST_NAME
    if not path.exists():
        raise SnapshotError(
            f"no snapshot manifest at {path}. Run `cohort-atlas snapshot` to create one."
        )
    return json.loads(path.read_text())


def verify(directory: Path) -> dict:
    """Recompute every checksum. A changed byte upstream stops the audit here."""
    manifest = read_manifest(directory)
    for name, entry in manifest["files"].items():
        path = directory / f"{name}.json"
        if not path.exists():
            raise SnapshotError(f"snapshot file missing: {path}")
        payload = path.read_bytes()
        actual = _sha256(payload)
        if actual != entry["sha256"]:
            raise SnapshotError(
                f"{name}.json does not match the manifest.\n"
                f"  expected sha256 {entry['sha256']}\n"
                f"  found    sha256 {actual}\n"
                "The frozen snapshot changed. Re-freeze deliberately rather than editing it."
            )
    return manifest


def load(directory: Path, name: str) -> object:
    """Load one verified resource from the snapshot."""
    verify(directory)
    return json.loads((directory / f"{name}.json").read_bytes())


def load_all(directory: Path) -> dict[str, object]:
    """Verify once, then load every resource."""
    manifest = verify(directory)
    return {name: json.loads((directory / f"{name}.json").read_bytes()) for name in manifest["files"]}
