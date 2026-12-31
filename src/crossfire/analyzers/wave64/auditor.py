"""Top-level Wave64 audit orchestration (single-file and parallel directory walks)."""

from __future__ import annotations

import json
import os
import re
import shlex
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
    SCAN_INCOMPLETE_RULE,
    AuditFinding,
    TargetArch,
    _is_build_file,
    _is_excluded,
    _normalize_target,
    load_audit_config,
)

_HEADER_SUFFIXES: frozenset[str] = frozenset({".h", ".hpp", ".cuh", ".hxx"})
_INCLUDE_LINE_RE = re.compile(r'^\s*#\s*include\s+["<]([^">]+)[">]')
_HIP_CMD_RE = re.compile(r"(?:\bhipcc\b|\bamdclang\b|-x\s+hip\b|-D\s*(?:USE_ROCM|__HIP_PLATFORM_AMD__)\b)")
_NVCC_CMD_RE = re.compile(r"(?:\bnvcc\b|-x\s+cu\b)")


def _extract_live_includes(text: str, *, target: TargetArch) -> list[str]:
    """Return `#include` targets that appear on non-CUDA-only lines."""
    cuda_only = _find_cuda_only_lines(text, target=target)
    includes: list[str] = []
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        if line_no in cuda_only:
            continue
        m = _INCLUDE_LINE_RE.match(raw_line)
        if m:
            includes.append(m.group(1).strip())
    return includes


def _parse_include_dirs(entry: dict[str, Any], base_dir: Path) -> list[Path]:
    """Extract -I / -isystem include directories from a compile_commands.json entry."""
    args: list[str] = []
    if isinstance(entry.get("arguments"), list):
        args = [str(a) for a in entry["arguments"]]
    elif isinstance(entry.get("command"), str):
        try:
            args = shlex.split(entry["command"])
        except ValueError:
            args = entry["command"].split()

    dirs: list[Path] = []
    idx = 0
    while idx < len(args):
        tok = args[idx]
        inc: str | None = None
        if tok in ("-I", "-isystem") and idx + 1 < len(args):
            inc = args[idx + 1]
            idx += 2
        elif tok.startswith("-I") and len(tok) > 2:
            inc = tok[2:]
            idx += 1
        elif tok.startswith("-isystem") and len(tok) > 8:
            inc = tok[8:]
            idx += 1
        else:
            idx += 1
        if inc:
            p = Path(inc)
            resolved = p if p.is_absolute() else (base_dir / p)
            try:
                dirs.append(resolved.resolve())
            except OSError:
                continue
    return dirs


def _resolve_compile_commands(
    cc_path: Path,
    root: Path,
    *,
    target: TargetArch,
) -> set[Path]:
    """Resolve active source files and live-included headers from compile_commands.json."""
    raw = json.loads(cc_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise TypeError("compile_commands.json must contain a JSON array")

    def _cmd_str(entry: dict[str, Any]) -> str:
        if isinstance(entry.get("command"), str):
            return entry["command"]
        if isinstance(entry.get("arguments"), list):
            return " ".join(str(a) for a in entry["arguments"])
        return ""

    valid_entries = [e for e in raw if isinstance(e, dict) and e.get("file")]
    hip_entries = [e for e in valid_entries if _HIP_CMD_RE.search(_cmd_str(e))]
    nvcc_entries = [e for e in valid_entries if _NVCC_CMD_RE.search(_cmd_str(e))]
    active_entries = hip_entries if (hip_entries and nvcc_entries) else valid_entries

    reachable: set[Path] = set()
    queue: list[tuple[Path, list[Path]]] = []

    for entry in active_entries:
        base_dir = Path(str(entry.get("directory") or cc_path.parent))
        src_raw = Path(str(entry["file"]))
        src_path = src_raw if src_raw.is_absolute() else (base_dir / src_raw)
        try:
            resolved_src = src_path.resolve()
        except OSError:
            continue
        if not resolved_src.is_file():
            continue
        inc_dirs = _parse_include_dirs(entry, base_dir)
        if resolved_src not in reachable:
            reachable.add(resolved_src)
            queue.append((resolved_src, inc_dirs))

    # Transitively resolve live-included headers within the scanned root
    while queue:
        cur_file, inc_dirs = queue.pop()
        try:
            text = cur_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        search_dirs = [cur_file.parent, *inc_dirs, root]
        for inc_rel in _extract_live_includes(text, target=target):
            for sdir in search_dirs:
                cand = sdir / inc_rel
                if cand.is_file():
                    try:
                        res_cand = cand.resolve()
                    except OSError:
                        break
                    if res_cand not in reachable:
                        reachable.add(res_cand)
                        if res_cand.is_relative_to(root):
                            queue.append((res_cand, inc_dirs))
                    break

    return reachable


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
    if not _is_build_file(filename) and "CF-HIP-001" not in {r.upper() for r in (ignore_rules or ())}:
        raw_lines = source.splitlines()
        hip_inc_re = re.compile(r'^\s*#\s*include\s+["<](?:hip/)?hip_runtime\.h[">]')
        hip_guard_re = re.compile(r"^\s*#\s*(?:if|ifdef|ifndef|elif)\b.*\b__HIP_PLATFORM_AMD__\b")
        hipcc_or_re = re.compile(
            r"\|\|.*\bdefined\s*\(?\s*__HIPCC__\b|\bdefined\s*\(?\s*__HIPCC__\b.*\|\|"
        )
        first_inc = next((idx + 1 for idx, ln in enumerate(raw_lines) if hip_inc_re.match(ln)), None)
        if first_inc is not None:
            for idx in range(first_inc - 1):
                if hip_guard_re.match(raw_lines[idx]) and not hipcc_or_re.search(raw_lines[idx]):
                    findings.append(
                        AuditFinding(
                            rule_id="CF-HIP-001",
                            severity="error",
                            file=filename,
                            line=idx + 1,
                            column=1,
                            snippet=raw_lines[idx].strip()[:120],
                            message="__HIP_PLATFORM_AMD__ is tested before <hip/hip_runtime.h> is included (line "
                            f"{first_inc}); this guard silently takes the CUDA branch.",
                            suggestion="Move #include <hip/hip_runtime.h> above any __HIP_PLATFORM_AMD__ preprocessor checks.",
                        )
                    )
                    break
    return findings


def _scan_failure(file: str, reason: str) -> AuditFinding:
    return AuditFinding(
        rule_id=SCAN_INCOMPLETE_RULE,
        severity="error",
        file=file,
        line=1,
        column=1,
        snippet="",
        message=f"Scan incomplete: {reason}.",
        suggestion="Check paths, excludes and compile_commands.json, or report the file.",
    )


def audit_path(
    path: Path | str,
    *,
    target: TargetArch | str | None = None,
    ignore_rules: Sequence[str] | set[str] | frozenset[str] | None = None,
    exclude: Sequence[str] | None = None,
    max_workers: int | None = None,
    compile_commands: Path | str | None = None,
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
        try:
            text = target_path.read_text(encoding="utf-8", errors="replace")
            return audit_source(
                text,
                filename=target_path.as_posix(),
                target=effective_target,
                ignore_rules=merged_ignores,
            )
        except Exception as exc:  # noqa: BLE001
            reason = f"{type(exc).__name__} while analysing file"
            return [_scan_failure(target_path.as_posix(), reason)]

    root = target_path.resolve()
    cc_reachable: set[Path] | None = None
    if compile_commands is not None:
        cc_path = Path(compile_commands)
        if not cc_path.is_file():
            raise FileNotFoundError(f"compile_commands.json not found: {compile_commands}")
        cc_reachable = _resolve_compile_commands(cc_path, root, target=effective_target)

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
            else:
                resolved = candidate.resolve()
            rel_posix = resolved.relative_to(root).as_posix()
            if _is_excluded(rel_posix, merged_excludes):
                continue
            if fname in _TARGET_FILENAMES or candidate.suffix.lower() in (
                _TARGET_SUFFIXES | {".cmake", ".mk"}
            ):
                if (
                    cc_reachable is not None
                    and not _is_build_file(fname)
                    and resolved not in cc_reachable
                ):
                    continue
                files_to_scan.append(candidate)

    sorted_files = sorted(files_to_scan, key=lambda p: p.as_posix())

    def _audit_one(file_path: Path) -> list[AuditFinding]:
        try:
            text = file_path.read_text(encoding="utf-8", errors="replace")
            return audit_source(
                text,
                filename=file_path.as_posix(),
                target=effective_target,
                ignore_rules=merged_ignores,
            )
        except Exception as exc:  # noqa: BLE001
            return [_scan_failure(file_path.as_posix(), f"{type(exc).__name__} while analysing file")]

    if not any(not _is_build_file(p.name) for p in sorted_files):
        return [_scan_failure(target_path.as_posix(), "no source files were selected for analysis")]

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
