"""Output formatters for Wave64 audit findings (terminal, JSON, SARIF, Markdown, HTML)."""

from __future__ import annotations

import html
import json
from dataclasses import asdict

from crossfire.analyzers.wave64.rules import (
    _EXTRA_SARIF_RULES,
    _RULE_CATALOG,
    _SARIF_SCHEMA,
    AuditFinding,
    Severity,
)

# ============================================================
# Output formatters
# ============================================================

def format_terminal(findings: list[AuditFinding]) -> str:
    """Format audit findings as a concise human-readable terminal report."""
    if not findings:
        return "No Wave64 or HIP migration issues found (0 findings)."

    lines: list[str] = []
    counts = {"error": 0, "warning": 0, "info": 0}
    for f in findings:
        counts[f.severity] = counts.get(f.severity, 0) + 1
        lines.append(
            f"{f.file}:{f.line}:{f.column}: {f.severity.upper()} [{f.rule_id}] {f.message}"
        )
        if f.snippet:
            lines.append(f"  | {f.snippet}")
        lines.append(f"  = suggestion: {f.suggestion}")

    lines.append(
        f"Summary: {len(findings)} finding(s) "
        f"({counts['error']} error(s), {counts['warning']} warning(s), {counts['info']} info)."
    )
    return "\n".join(lines)


def format_json(findings: list[AuditFinding]) -> str:
    """Format audit findings as structured JSON."""
    counts = {"error": 0, "warning": 0, "info": 0}
    for f in findings:
        counts[f.severity] = counts.get(f.severity, 0) + 1

    payload = {
        "findings": [asdict(f) for f in findings],
        "summary": {
            "total": len(findings),
            "errors": counts["error"],
            "warnings": counts["warning"],
            "info": counts["info"],
        },
    }
    return json.dumps(payload, indent=2)


def _sarif_level(severity: Severity) -> str:
    if severity == "info":
        return "note"
    return severity


def format_sarif(findings: list[AuditFinding]) -> str:
    """Format audit findings as SARIF 2.1.0 JSON for CI/GitHub Code Scanning."""
    combined_catalog = {**_RULE_CATALOG}
    for f in findings:
        if f.rule_id not in combined_catalog and f.rule_id in _EXTRA_SARIF_RULES:
            combined_catalog[f.rule_id] = _EXTRA_SARIF_RULES[f.rule_id]
    rule_ids = list(combined_catalog.keys())
    rule_index = {rid: idx for idx, rid in enumerate(rule_ids)}

    rules = []
    for rid in rule_ids:
        meta = combined_catalog[rid]
        rules.append(
            {
                "id": rid,
                "name": meta["name"],
                "shortDescription": {"text": meta["short"]},
                "fullDescription": {"text": meta["full"]},
                "help": {"text": meta["help"]},
                "defaultConfiguration": {"level": meta["level"]},
            }
        )

    results = []
    for f in findings:
        uri = f.file.replace("\\", "/") if f.file != "<input>" else f.file
        result_obj: dict = {
            "ruleId": f.rule_id,
            "level": _sarif_level(f.severity),
            "message": {"text": f"{f.message} Suggestion: {f.suggestion}"},
            "locations": [
                {
                    "physicalLocation": {
                        "artifactLocation": {"uri": uri},
                        "region": {
                            "startLine": f.line,
                            "startColumn": f.column,
                            "snippet": {"text": f.snippet},
                        },
                    }
                }
            ],
            "properties": {"suggestion": f.suggestion},
        }
        if f.rule_id in rule_index:
            result_obj["ruleIndex"] = rule_index[f.rule_id]
        results.append(result_obj)

    try:
        from crossfire import __version__ as _driver_version
    except ImportError:
        _driver_version = "1.0.2"

    sarif = {
        "$schema": _SARIF_SCHEMA,
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "Crossfire Wave64 Auditor",
                        "version": _driver_version,
                        "rules": rules,
                    }
                },
                "results": results,
            }
        ],
    }
    return json.dumps(sarif, indent=2)


def _escape_md_cell(text: str) -> str:
    """Escape HTML tags (<, >, &), pipes, backticks, and newlines for Markdown tables."""
    single_line = str(text).replace("\r", " ").replace("\n", " ").strip()
    return html.escape(single_line, quote=False).replace("|", "\\|").replace("`", "\\`")


def format_markdown(findings: list[AuditFinding]) -> str:
    """Format audit findings as GitHub-flavored Markdown with escaped C++/CUDA markup."""
    errors = sum(1 for f in findings if f.severity == "error")
    warnings = sum(1 for f in findings if f.severity == "warning")
    infos = sum(1 for f in findings if f.severity == "info")

    lines = [
        "# Crossfire Wave64 & ROCm Audit Report",
        "",
        f"**Total:** {len(findings)} | **Errors:** {errors} | **Warnings:** {warnings} | **Info:** {infos}",
        "",
    ]
    if not findings:
        lines.append("No Wave64 or ROCm portability hazards detected.")
        return "\n".join(lines) + "\n"

    lines.extend(
        [
            "| Severity | Rule | Location | Message | Snippet |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for f in findings:
        sev = _escape_md_cell(f.severity.upper())
        rule = _escape_md_cell(f.rule_id)
        loc = _escape_md_cell(f"{f.file}:{f.line}:{f.column}")
        msg = _escape_md_cell(f.message)
        snip = _escape_md_cell(f.snippet)
        lines.append(f"| `{sev}` | `{rule}` | `{loc}` | {msg} | <code>{snip}</code> |")
    return "\n".join(lines) + "\n"


def format_html(findings: list[AuditFinding]) -> str:
    """Format audit findings as a standalone HTML report with all fields HTML-escaped."""
    errors = sum(1 for f in findings if f.severity == "error")
    warnings = sum(1 for f in findings if f.severity == "warning")
    infos = sum(1 for f in findings if f.severity == "info")

    rows: list[str] = []
    for f in findings:
        sev_cls = html.escape(f.severity, quote=True)
        sev = html.escape(f.severity.upper(), quote=True)
        rule = html.escape(f.rule_id, quote=True)
        loc = html.escape(f"{f.file}:{f.line}:{f.column}", quote=True)
        msg = html.escape(f.message, quote=True)
        snip = html.escape(f.snippet, quote=True)
        sug = html.escape(f.suggestion, quote=True)
        rows.append(
            f'<tr class="sev-{sev_cls}">'
            f"<td><code>{sev}</code></td>"
            f"<td><code>{rule}</code></td>"
            f"<td><code>{loc}</code></td>"
            f"<td>{msg}<br><small>{sug}</small></td>"
            f"<td><pre><code>{snip}</code></pre></td>"
            f"</tr>"
        )

    body = (
        "<table><thead><tr>"
        "<th>Severity</th><th>Rule</th><th>Location</th><th>Message</th><th>Snippet</th>"
        "</tr></thead><tbody>" + "\n".join(rows) + "</tbody></table>"
        if rows
        else "<p>No Wave64 or ROCm portability hazards detected.</p>"
    )
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        "<title>Crossfire Wave64 &amp; ROCm Audit Report</title></head><body>\n"
        "<h1>Crossfire Wave64 &amp; ROCm Audit Report</h1>\n"
        f"<p>Total: {len(findings)} | Errors: {errors} | Warnings: {warnings} | Info: {infos}</p>\n"
        f"{body}\n"
        "</body></html>\n"
    )
