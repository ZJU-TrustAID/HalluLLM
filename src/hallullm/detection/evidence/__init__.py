"""Claim-level external-evidence verification components."""

from hallullm.detection.evidence.claims import ClaimDecomposer
from hallullm.detection.evidence.corpus import load_textbook_evidence
from hallullm.detection.evidence.factscore import FActScoreScorer
from hallullm.detection.evidence.retrieval import LocalCorpusRetriever
from hallullm.detection.evidence.verification import (
    ClaimVerdict,
    NLIEvidenceVerifier,
)

__all__ = [
    "ClaimDecomposer",
    "ClaimVerdict",
    "FActScoreScorer",
    "LocalCorpusRetriever",
    "NLIEvidenceVerifier",
    "load_textbook_evidence",
]
