"""Errors that stop the audit.

Every one of these exists because the alternative is a plausible wrong report.
A cohort audit that silently accepts bad input produces numbers that look fine
and are not, which is worse than a crash.
"""


class CohortAtlasError(Exception):
    """Base class for every error this project raises deliberately."""


class SnapshotError(CohortAtlasError):
    """The frozen snapshot is missing, incomplete or no longer matches its manifest."""


class DuplicateSampleError(CohortAtlasError):
    """A patient carries more than one expression sample.

    Aggregating would count one person's death twice and nothing downstream
    could detect it, so the join stops instead.
    """


class InconsistentOutcomeError(CohortAtlasError):
    """A survival record contradicts itself.

    A death with no time, or a status outside the declared vocabulary.
    Defaulting to censored would silently turn deaths into survivors.
    """


class UnsupportedHorizonError(CohortAtlasError):
    """A horizon the cohort cannot support.

    Beyond the last observed event, or leaving fewer than the declared minimum
    number of events. Returning a number computed from almost nothing is worse
    than refusing.
    """


class FoldError(CohortAtlasError):
    """The fold assignment does not match the cohort it is supposed to describe.

    Decision D16 freezes the split before the models that will be scored on it
    exist. A mismatch means either the cohort moved or the file did, and
    reconciling it quietly would let a later run train on a different set.
    """


class ProtocolError(CohortAtlasError):
    """A run departs from the pre-registration.

    Not a bug: a request to do something the protocol did not authorise. The way
    through is a disclosed deviation in docs/pre-registration.md, not a flag.
    """


class LeakageError(CohortAtlasError):
    """A step learned from data was fitted on rows it was not supposed to see.

    Plan 01's ladder, as a runtime check. Leakage does not crash and does not
    look wrong: it inflates the result quietly and in the flattering direction,
    so the only defence is a guard that refuses to proceed.
    """
