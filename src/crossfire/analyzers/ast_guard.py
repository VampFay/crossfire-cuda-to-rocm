"""Tree-sitter AST-parse guard and dry-run writer for CUDA/HIP source rewrites.

Any automated code fixer or rewriter (e.g. Wave64 auto-fixers) must pass
rewritten source through :func:`validate_cuda_rewrite` or
:func:`safe_write_cuda_rewrite` before modifying files on disk, ensuring no new
syntax errors are introduced.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from pathlib import Path

from crossfire.analyzers.wave64_auditor import _get_tree_sitter_parser


@dataclass(frozen=True)
class SyntaxErrorSpan:
    """Location of a Tree-sitter ``ERROR`` or ``MISSING`` node."""

    kind: str  # "ERROR" or "MISSING"
    line: int  # 1-based
    column: int  # 1-based


@dataclass(frozen=True)
class RewriteValidationResult:
    """Outcome of AST-validating a proposed CUDA/HIP source rewrite."""

    ok: bool
    original_errors: int
    rewritten_errors: int
    new_errors: int
    error_spans: tuple[SyntaxErrorSpan, ...] = field(default_factory=tuple)
    written: bool = False
    dry_run: bool = False
    diff: str = ""
    reason: str = ""


def _collect_syntax_errors(source: str) -> list[SyntaxErrorSpan]:
    """Parse C++/CUDA source with Tree-sitter and collect all ERROR/MISSING nodes."""
    parser = _get_tree_sitter_parser()
    if parser is None:
        raise RuntimeError(
            "Tree-sitter C++ parser is unavailable; cannot AST-validate rewrite safely."
        )

    tree = parser.parse(source.encode("utf-8"))
    spans: list[SyntaxErrorSpan] = []
    if not tree.root_node.has_error:
        return spans

    stack = [tree.root_node]
    while stack:
        node = stack.pop()
        if node.type == "ERROR":
            row, col = node.start_point
            spans.append(SyntaxErrorSpan(kind="ERROR", line=row + 1, column=col + 1))
            continue
        if node.is_missing:
            row, col = node.start_point
            spans.append(SyntaxErrorSpan(kind="MISSING", line=row + 1, column=col + 1))
            continue
        if node.has_error:
            stack.extend(reversed(node.children))

    spans.sort(key=lambda s: (s.line, s.column, s.kind))
    return spans


def _build_unified_diff(original: str, rewritten: str, filename: str) -> str:
    return "".join(
        difflib.unified_diff(
            original.splitlines(keepends=True),
            rewritten.splitlines(keepends=True),
            fromfile=f"a/{filename}",
            tofile=f"b/{filename}",
        )
    )


def validate_cuda_rewrite(
    original_source: str,
    rewritten_source: str,
    *,
    filename: str = "<memory>.cu",
    allow_existing_errors: bool = True,
) -> RewriteValidationResult:
    """Verify ``rewritten_source`` parses with Tree-sitter and introduces zero new syntax errors."""
    orig_spans = _collect_syntax_errors(original_source)
    new_spans = _collect_syntax_errors(rewritten_source)

    orig_count = len(orig_spans)
    new_count = len(new_spans)
    added = max(0, new_count - orig_count)
    diff = _build_unified_diff(original_source, rewritten_source, filename)

    if not allow_existing_errors and new_count > 0:
        return RewriteValidationResult(
            ok=False,
            original_errors=orig_count,
            rewritten_errors=new_count,
            new_errors=added,
            error_spans=tuple(new_spans),
            diff=diff,
            reason=f"Rewritten source has {new_count} Tree-sitter syntax error(s).",
        )

    if new_count > orig_count:
        return RewriteValidationResult(
            ok=False,
            original_errors=orig_count,
            rewritten_errors=new_count,
            new_errors=added,
            error_spans=tuple(new_spans),
            diff=diff,
            reason=(
                f"Rewrite introduced {added} new Tree-sitter syntax error(s) "
                f"({orig_count} -> {new_count})."
            ),
        )

    return RewriteValidationResult(
        ok=True,
        original_errors=orig_count,
        rewritten_errors=new_count,
        new_errors=0,
        error_spans=tuple(new_spans),
        diff=diff,
    )


def safe_write_cuda_rewrite(
    path: str | Path,
    rewritten_source: str,
    *,
    dry_run: bool = False,
    allow_existing_errors: bool = True,
) -> RewriteValidationResult:
    """AST-validate ``rewritten_source`` against ``path`` and write only if valid and not dry-run."""
    target = Path(path)
    original_source = target.read_text(encoding="utf-8")
    result = validate_cuda_rewrite(
        original_source,
        rewritten_source,
        filename=str(target),
        allow_existing_errors=allow_existing_errors,
    )

    if not result.ok or dry_run:
        return RewriteValidationResult(
            ok=result.ok,
            original_errors=result.original_errors,
            rewritten_errors=result.rewritten_errors,
            new_errors=result.new_errors,
            error_spans=result.error_spans,
            written=False,
            dry_run=dry_run,
            diff=result.diff,
            reason=result.reason,
        )

    if rewritten_source != original_source:
        target.write_text(rewritten_source, encoding="utf-8")
        written = True
    else:
        written = False

    return RewriteValidationResult(
        ok=True,
        original_errors=result.original_errors,
        rewritten_errors=result.rewritten_errors,
        new_errors=0,
        error_spans=result.error_spans,
        written=written,
        dry_run=False,
        diff=result.diff,
    )
