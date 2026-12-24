"""Top-level Wave64 audit orchestration (single-file and parallel directory walks)."""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

from crossfire.analyzers.wave64.ast_checks import (
    _run_regex_audit,
    _run_tree_sitter_audit,
)
from crossfire.analyzers.wave64.masking import (
    _extract_suppressed_lines,
    _find_cuda_only_lines,
    _get_tree_sitter_parser,
    _LineIndex,
)
from crossfire.analyzers.wave64.rules import (
    _TARGET_FILENAMES,
    _TARGET_SUFFIXES,
    _W64_CDNA_ONLY_RULES,
    AuditFinding,
    TargetArch,
    _is_build_file,
    _is_excluded,
    _normalize_target,
    load_audit_config,
)


def _resolve_tree_sitter_parser():
    """Resolve parser, honoring monkeypatches on wave64_auditor._get_tree_sitter_parser."""
    facade = sys.modules.get("crossfire.analyzers.wave64_auditor")
    if facade is not None:
        getter = getattr(facade, "_get_tree_sitter_parser", None)
        if callable(getter) and getter is not _get_tree_sitter_parser:
            return getter()
    return _get_tree_sitter_parser()


def audit_source(
    source: str,
    filename: str = "<input>",
    *,
    target: TargetArch | str = "all",
    ignore_rules: Sequence[str] | set[str] | frozenset[str] | None = None,
) -> list[AuditFinding]:
    """Audit a CUDA/HIP/build source string and return sorted deterministic findings."""
    if not source:
        return []

    norm_target = _normalize_target(target)
    norm_ignores = frozenset(r.strip().upper() for r in (ignore_rules or ()) if r.strip())
    effective_ignores = (
        norm_ignores | _W64_CDNA_ONLY_RULES if norm_target == "rdna" else norm_ignores
    )
    line_index = _LineIndex(source)
    suppressed_lines = _extract_suppressed_lines(source)
    cuda_only_lines = (
        _find_cuda_only_lines(source, target=norm_target)
        if not _is_build_file(filename)
        else set()
    )

    findings: list[AuditFinding] = []
    seen: set[tuple[str, int, int]] = set()

    parsed_tree: tuple[bytes, Any] | None = None
    if not _is_build_file(filename):
        parser = _resolve_tree_sitter_parser()
        if parser is not None:
            try:
                source_bytes = source.encode("utf-8")
                parsed_tree = (source_bytes, parser.parse(source_bytes))
            except (UnicodeDecodeError, RuntimeError, TypeError, ValueError):
                parsed_tree = None

        _run_tree_sitter_audit(
            source,
            filename,
            line_index,
            findings,
            seen,
            suppressed_lines=suppressed_lines,
            ignore_rules=effective_ignores,
            cuda_only_lines=cuda_only_lines,
            parsed_tree=parsed_tree,
        )

    _run_regex_audit(
        source,
        filename,
        line_index,
        findings,
        seen,
        target=norm_target,
        suppressed_lines=suppressed_lines,
        ignore_rules=effective_ignores,
        cuda_only_lines=cuda_only_lines,
        parsed_tree=parsed_tree,
    )

    if norm_target == "all":
        findings = [
            replace(f, message=f"{f.message} (CDNA Wave64)")
            if f.rule_id in _W64_CDNA_ONLY_RULES and "(CDNA Wave64)" not in f.message
            else f
            for f in findings
        ]

    findings.sort(key=lambda f: (f.file, f.line, f.column, f.rule_id))
    return findings


def audit_path(
    path: Path | str,
    *,
    target: TargetArch | str | None = None,
    ignore_rules: Sequence[str] | set[str] | frozenset[str] | None = None,
    exclude: Sequence[str] | None = None,
    max_workers: int | None = None,
) -> list[AuditFinding]:
    """Audit a single file or recursively scan a directory for CUDA/C++/build files."""
    target_path = Path(path)
    if not target_path.exists():
        raise FileNotFoundError(f"Audit path does not exist: {path}")

    cfg = load_audit_config(target_path)
    effective_target = _normalize_target(target if target is not None else cfg.target)
    merged_ignores = set(cfg.ignore)
    if ignore_rules:
        merged_ignores.update(r.strip().upper() for r in ignore_rules if r.strip())
    merged_excludes = list(cfg.exclude)
    if exclude:
        merged_excludes.extend(exclude)

    if target_path.is_file():
        text = target_path.read_text(encoding="utf-8", errors="replace")
        return audit_source(
            text,
            filename=target_path.as_posix(),
            target=effective_target,
            ignore_rules=merged_ignores,
        )

    root = target_path.resolve()
    files_to_scan: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(target_path, followlinks=False):
        safe_dirnames: list[str] = []
        for d in sorted(dirnames):
            dir_candidate = Path(dirpath) / d
            if dir_candidate.is_symlink():
                continue
            try:
                rel_dir = dir_candidate.resolve().relative_to(root).as_posix()
            except (OSError, ValueError):
                continue
            if not _is_excluded(rel_dir, merged_excludes):
                safe_dirnames.append(d)
        dirnames[:] = safe_dirnames
        for fname in sorted(filenames):
            candidate = Path(dirpath) / fname
            if candidate.is_symlink():
                try:
                    resolved = candidate.resolve(strict=True)
                except OSError:
                    continue
                if not resolved.is_relative_to(root):
                    continue
            rel_posix = candidate.resolve().relative_to(root).as_posix()
            if _is_excluded(rel_posix, merged_excludes):
                continue
            if fname in _TARGET_FILENAMES or candidate.suffix.lower() in (
                _TARGET_SUFFIXES | {".cmake", ".mk"}
            ):
                files_to_scan.append(candidate)

    sorted_files = sorted(files_to_scan, key=lambda p: p.as_posix())

    def _audit_one(file_path: Path) -> list[AuditFinding]:
        text = file_path.read_text(encoding="utf-8", errors="replace")
        return audit_source(
            text,
            filename=file_path.as_posix(),
            target=effective_target,
            ignore_rules=merged_ignores,
        )

    all_findings: list[AuditFinding] = []
    workers = (
        max_workers
        if max_workers is not None
        else min(8, max(1, os.cpu_count() or 1))
    )
    if len(sorted_files) >= 8 and workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for file_findings in executor.map(_audit_one, sorted_files):
                all_findings.extend(file_findings)
    else:
        for file_path in sorted_files:
            all_findings.extend(_audit_one(file_path))

    return all_findings

