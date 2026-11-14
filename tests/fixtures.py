"""Tiny synthetic snapshots. Small enough to reason about, shaped like the real thing."""

from __future__ import annotations


def patient_row(pid: str, attr: str, value: str) -> dict:
    return {"patientId": pid, "clinicalAttributeId": attr, "value": value}


def sample_row(sid: str, attr: str, value: str) -> dict:
    return {"sampleId": sid, "clinicalAttributeId": attr, "value": value}


FULL_ATTRS = {
    "OS_STATUS": "1:DECEASED",
    "OS_MONTHS": "40",
    "AGE_AT_DIAGNOSIS": "61",
    "NPI": "4.044",
    "LYMPH_NODES_EXAMINED_POSITIVE": "0",
    "ER_IHC": "Positve",
    "HER2_SNP6": "NEUTRAL",
    "CHEMOTHERAPY": "NO",
    "HORMONE_THERAPY": "YES",
    "RADIO_THERAPY": "YES",
    "VITAL_STATUS": "Died of Disease",
    "COHORT": "1",
}


def make(patients: dict[str, dict], expression: list[str] | None = None) -> dict:
    """Build a snapshot from {patient_id: {attr: value}}.

    Sample ids equal patient ids, as METABRIC's do. `expression` defaults to
    every patient having one expression sample.
    """
    patient_clinical, sample_clinical, samples = [], [], []
    for pid, attrs in patients.items():
        for attr, value in attrs.items():
            if attr in ("GRADE", "TUMOR_SIZE"):
                sample_clinical.append(sample_row(pid, attr, value))
            else:
                patient_clinical.append(patient_row(pid, attr, value))
        samples.append({"sampleId": pid, "patientId": pid})
    ids = list(patients) if expression is None else expression
    return {
        "patient-clinical": patient_clinical,
        "sample-clinical": sample_clinical,
        "samples": samples,
        "mrna-sample-ids": ids,
    }


def eligible(pid: str = "P1", **overrides: str) -> dict:
    attrs = dict(FULL_ATTRS)
    attrs.update(overrides)
    return {pid: attrs}
