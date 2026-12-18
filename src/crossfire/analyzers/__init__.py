"""Analyzers package — static analysis and Wave64 auditing of CUDA source code."""
from __future__ import annotations

from typing import Any

__all__ = [
    "AuditConfig",
    "AuditFinding",
    "CudaAnalyzer",
    "analyze_cuda",
    "audit_path",
    "audit_source",
    "format_json",
    "format_sarif",
    "format_terminal",
    "load_audit_config",
]

_WAVE64_EXPORTS = frozenset({
    "AuditConfig",
    "AuditFinding",
    "audit_path",
    "audit_source",
    "format_json",
    "format_sarif",
    "format_terminal",
    "load_audit_config",
})
_CUDA_ANALYZER_EXPORTS = frozenset({"CudaAnalyzer", "analyze_cuda"})


def __getattr__(name: str) -> Any:
    if name in _WAVE64_EXPORTS:
        from crossfire.analyzers import wave64_auditor

        return getattr(wave64_auditor, name)
    if name in _CUDA_ANALYZER_EXPORTS:
        from crossfire.analyzers import cuda_analyzer

        return getattr(cuda_analyzer, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
