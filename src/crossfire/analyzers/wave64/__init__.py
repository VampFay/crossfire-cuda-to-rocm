"""Modular Wave64 & ROCm static auditor package."""

from __future__ import annotations

from crossfire.analyzers.wave64.auditor import audit_path, audit_source
from crossfire.analyzers.wave64.rules import (
    _RULE_CATALOG,
    AuditConfig,
    AuditFinding,
    Severity,
    TargetArch,
    filter_against_baseline,
    finding_fingerprint,
    load_audit_config,
)
from crossfire.analyzers.wave64.sarif import (
    format_html,
    format_json,
    format_markdown,
    format_sarif,
    format_terminal,
)

__all__ = [
    "_RULE_CATALOG",
    "AuditConfig",
    "AuditFinding",
    "Severity",
    "TargetArch",
    "audit_path",
    "audit_source",
    "filter_against_baseline",
    "finding_fingerprint",
    "format_html",
    "format_json",
    "format_markdown",
    "format_sarif",
    "format_terminal",
    "load_audit_config",
]
