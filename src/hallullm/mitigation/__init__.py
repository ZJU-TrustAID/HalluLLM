"""Hallucination mitigation toolkit."""

from __future__ import annotations

from hallullm._version import __version__
from hallullm.mitigation.api.mitigate import Mitigator
from hallullm.mitigation.api.report import ComparisonReport, MitigationReport

__all__ = ["ComparisonReport", "MitigationReport", "Mitigator", "__version__"]
