"""Tree-sitter parser lifecycle, comment/string masking, and preprocessor guard analysis."""

from __future__ import annotations

import re
import threading
from bisect import bisect_right
from typing import Any

from crossfire.analyzers.wave64.rules import TargetArch

# ============================================================
# Lazy tree-sitter & comment-masking helpers (zero hard deps)
# ============================================================

_ts_language = None
_ts_init_attempted = False
_ts_available = False
_ts_init_lock = threading.Lock()
_ts_thread_local = threading.local()


def _get_tree_sitter_parser():
    """Lazily initialize a thread-local tree-sitter C/C++ parser."""
    global _ts_language, _ts_init_attempted, _ts_available
    if not _ts_init_attempted:
        with _ts_init_lock:
            if not _ts_init_attempted:
                _ts_init_attempted = True
                try:
                    import tree_sitter
                    import tree_sitter_cpp as ts_cpp

                    _ts_language = tree_sitter.Language(ts_cpp.language())
                    _ts_available = True
                except (ImportError, OSError, RuntimeError, TypeError, ValueError):
                    _ts_language = None
                    _ts_available = False
    if not _ts_available or _ts_language is None:
        return None
    parser = getattr(_ts_thread_local, "parser", None)
    if parser is None:
        import tree_sitter

        parser = tree_sitter.Parser(_ts_language)
        _ts_thread_local.parser = parser
    return parser


class _LineIndex:
    """Maps UTF-8 byte offsets and string character offsets to 1-indexed (line, col)."""

    def __init__(self, source: str) -> None:
        self.lines: list[str] = source.split("\n")
        self.line_starts: list[int] = [0]
        for line in self.lines[:-1]:
            self.line_starts.append(self.line_starts[-1] + len(line) + 1)

    def from_char_offset(self, offset: int) -> tuple[int, int]:
        row = bisect_right(self.line_starts, offset) - 1
        row = max(0, min(row, len(self.lines) - 1))
        col = offset - self.line_starts[row] + 1
        return row + 1, max(1, col)

    def from_ts_point(self, point) -> tuple[int, int]:
        row = max(0, min(int(point.row), len(self.lines) - 1))
        byte_col = max(0, int(point.column))
        line_bytes = self.lines[row].encode("utf-8")
        char_col = len(line_bytes[:byte_col].decode("utf-8", errors="replace")) + 1
        return row + 1, max(1, char_col)

    def snippet_at(self, line: int) -> str:
        idx = max(0, min(line - 1, len(self.lines) - 1))
        return self.lines[idx].rstrip("\r").strip()


_CPP_LEX_RE = re.compile(
    r"//[^\n]*"
    r"|/\*[\s\S]*?(?:\*/|\Z)"
    r'|R"([^()\\\n ]*)\([\s\S]*?(?:\)\1"|\Z)'
    r'|"(?:\\[\s\S]|[^"\\])*(?:"|\Z)'
    r"|'(?:\\[\s\S]|[^'\\])*(?:'|\Z)",
)
_NON_NEWLINE_RE = re.compile(r"[^\n]")


def _blank_preserving_newlines(match: re.Match[str]) -> str:
    token = match.group(0)
    if "\n" not in token:
        return " " * len(token)
    return _NON_NEWLINE_RE.sub(" ", token)


def _blank_comments_only(match: re.Match[str]) -> str:
    token = match.group(0)
    if token.startswith(("//", "/*")):
        if "\n" not in token:
            return " " * len(token)
        return _NON_NEWLINE_RE.sub(" ", token)
    return token


def _strip_cpp_comments_and_strings(source: str) -> str:
    """Replace comments and string/char literals with spaces while preserving newlines."""
    return _CPP_LEX_RE.sub(_blank_preserving_newlines, source)


def _mask_cpp_comments_only(source: str) -> str:
    """Replace C/C++ comments with spaces while preserving string literals and newlines."""
    return _CPP_LEX_RE.sub(_blank_comments_only, source)


def _mask_hash_comments(source: str) -> str:
    """Replace `# ...` comments in build files with spaces while keeping quoted flags."""
    out: list[str] = []
    n = len(source)
    i = 0
    in_quote: str | None = None
    while i < n:
        ch = source[i]
        if ch == "\n":
            in_quote = None
            out.append(ch)
            i += 1
            continue
        if in_quote is not None:
            out.append(ch)
            i += 1
            if ch == "\\" and i < n and source[i] != "\n":
                out.append(source[i])
                i += 1
                continue
            if ch == in_quote:
                in_quote = None
            continue
        if ch in ('"', "'"):
            in_quote = ch
            out.append(ch)
            i += 1
            continue
        if ch == "#":
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


# ============================================================
# Inline ignore comments & preprocessor / device-scope tracking
# ============================================================

_IGNORE_COMMENT_RE = re.compile(
    r"(?://|/\*)\s*crossfire-ignore(?:\s*:\s*([^\n*/]+))?"
)
_RULE_ID_TOKEN_RE = re.compile(r"\bCF-[A-Z0-9]+-\d+\b")


def _extract_suppressed_lines(source: str) -> dict[int, set[str] | None]:
    """Parse ``// crossfire-ignore`` comments into 1-indexed line -> rule filter."""
    suppressed: dict[int, set[str] | None] = {}
    for lineno, line in enumerate(source.splitlines(), start=1):
        match = _IGNORE_COMMENT_RE.search(line)
        if not match:
            continue
        spec = match.group(1)
        if spec is None or not spec.strip():
            suppressed[lineno] = None  # suppress all rules on this line
        else:
            rule_ids = {rid.upper() for rid in _RULE_ID_TOKEN_RE.findall(spec.upper())}
            if rule_ids:
                existing = suppressed.get(lineno)
                if existing is None and lineno in suppressed:
                    continue
                merged = set(existing or set())
                merged.update(rule_ids)
                suppressed[lineno] = merged
            else:
                suppressed[lineno] = None
    return suppressed


_PP_DIRECTIVE_RE = re.compile(r"^\s*#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)$")
_HIP_GUARD_NAMES = (
    r"__HIP_PLATFORM_AMD__|__HIP_PLATFORM_HCC__|__HIP__|__HIPCC__|"
    r"GGML_USE_HIP|USE_ROCM|USE_AMD_ROCM|HAVE_HIP|WITH_HIP|"
    r"BNB_HIP|BUILD_HIP|C10_HIP|TORCH_USE_HIP|ENABLE_HIP"
)
_HIP_POS_MACRO_RE = re.compile(rf"\b(?:{_HIP_GUARD_NAMES})\b")
_HIP_NEG_EXPR_RE = re.compile(
    rf"!\s*(?:defined\s*\(\s*(?:{_HIP_GUARD_NAMES})\s*\)|(?:{_HIP_GUARD_NAMES})\b)"
)
_CDNA_GUARD_NAMES = r"__GFX9__|__gfx9\w*__|IS_CDNA\w*"
_CDNA_POS_MACRO_RE = re.compile(rf"\b(?:{_CDNA_GUARD_NAMES})\b")
_CDNA_NEG_EXPR_RE = re.compile(
    rf"!\s*(?:defined\s*\(\s*(?:{_CDNA_GUARD_NAMES})\s*\)|(?:{_CDNA_GUARD_NAMES})\b)"
)
_WAVE32_ONLY_EXPR_RE = re.compile(r"\b__AMDGCN_WAVEFRONT_SIZE(?:__)?\s*==\s*32[uU]?\b")
_WAVE64_ONLY_EXPR_RE = re.compile(r"\b__AMDGCN_WAVEFRONT_SIZE(?:__)?\s*==\s*64[uU]?\b")
_PRE_ROCM7_EXPR_RE = re.compile(
    r"\bROCM_VERSION_MAJOR\s*(?:<\s*7\b|<=\s*6\b|==\s*[1-6]\b)"
    r"|\bROCM_VERSION\s*<\s*70000\b"
    r"|\bHIP_VERSION_MAJOR\s*(?:<\s*7\b|<=\s*6\b|==\s*[1-6]\b)"
    r"|\bHIP_VERSION\s*<\s*70000000\b"
)
_ROCM7_PLUS_EXPR_RE = re.compile(
    r"\bROCM_VERSION_MAJOR\s*>=\s*7\b|\bROCM_VERSION\s*>=\s*70000\b"
    r"|\bHIP_VERSION_MAJOR\s*>=\s*7\b|\bHIP_VERSION\s*>=\s*70000000\b"
)
_CUDA_GUARD_NAMES = (
    r"__CUDA_ARCH__|__CUDACC__|__CUDACC_VER_MAJOR__|__NVCC__|"
    r"CUDART_VERSION|CUDA_VERSION|GGML_CUDA_ARCH|"
    r"CP_ASYNC_AVAILABLE|TMA_AVAILABLE|CUDA_TENSOR_CORE_AVAILABLE|"
    r"(?!AMD_|HIP_|ROCM_|CDNA_|RDNA_)[A-Za-z0-9_]*_MMA_AVAILABLE"
)
_CUDA_ONLY_MACRO_RE = re.compile(rf"\b(?:{_CUDA_GUARD_NAMES})\b")
_CUDA_NEG_EXPR_RE = re.compile(
    rf"!\s*(?:defined\s*\(\s*(?:{_CUDA_GUARD_NAMES})\s*\)|(?:{_CUDA_GUARD_NAMES})\b)"
)
_CUDA_POS_DEFINED_RE = re.compile(
    rf"(?<![!\w])defined\s*\(\s*(?:{_CUDA_GUARD_NAMES})\s*\)"
)
_CUDA_LT_EXPR_RE = re.compile(
    r"\b(?:__CUDA_ARCH__|CUDART_VERSION|CUDA_VERSION|GGML_CUDA_ARCH)\s*(?:<|<=)\s*(?:[1-9]\d*|[A-Za-z_]\w*)"
)
_CUDA_GE_EXPR_RE = re.compile(
    r"\b(?:__CUDA_ARCH__|CUDART_VERSION|CUDA_VERSION|GGML_CUDA_ARCH)\s*(?:>=|>|==)\s*(?:[1-9]\d*|[A-Za-z_]\w*)"
)
_HIP_ALIAS_DEFINE_RE = re.compile(
    r"^\s*#\s*define\s+([A-Za-z_]\w*)\s+(?:hip|roc|miopen|rccl)\w*\b",
    re.MULTILINE | re.IGNORECASE,
)


def _classify_pp_condition(directive: str, rest: str) -> str:
    """Classify preprocessor condition as hip_pos, hip_neg, cuda_only, cdna_pos, cdna_neg, or other."""
    clean = _mask_cpp_comments_only(rest).strip()
    if directive == "ifdef":
        if _HIP_POS_MACRO_RE.search(clean):
            return "hip_pos"
        if _CDNA_POS_MACRO_RE.search(clean):
            return "cdna_pos"
        if _CUDA_ONLY_MACRO_RE.search(clean):
            return "cuda_only"
        return "other"
    if directive == "ifndef":
        if _HIP_POS_MACRO_RE.search(clean):
            return "hip_neg"
        if _CDNA_POS_MACRO_RE.search(clean):
            return "cdna_neg"
        if _CUDA_ONLY_MACRO_RE.search(clean):
            return "hip_pos"
        return "other"

    # `#if` or `#elif`
    has_or = "||" in clean
    has_and = "&&" in clean
    has_hip_neg = bool(_HIP_NEG_EXPR_RE.search(clean))
    has_hip_pos = bool(_HIP_POS_MACRO_RE.search(clean)) and not (has_hip_neg and not has_or)
    has_cuda = bool(_CUDA_ONLY_MACRO_RE.search(clean))
    has_cuda_neg = bool(_CUDA_NEG_EXPR_RE.search(clean))
    has_cuda_pos_def = bool(_CUDA_POS_DEFINED_RE.search(clean))
    has_cuda_lt = bool(_CUDA_LT_EXPR_RE.search(clean))
    has_cuda_ge = bool(_CUDA_GE_EXPR_RE.search(clean))

    # Purely negated HIP guard (e.g. `#if !defined(GGML_USE_HIP) && ...`)
    if has_hip_neg and not has_or:
        return "hip_neg"
    # `#if !defined(__CUDA_ARCH__)` or `#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 700`
    if has_cuda_neg and not has_cuda_ge and not has_cuda_pos_def:
        return "hip_pos"
    # `#if __CUDA_ARCH__ < 700` (without `defined(__CUDA_ARCH__) &&`): evaluates 0 < 700 -> true on HIP
    if has_cuda_lt and not has_cuda_pos_def and not has_cuda_ge:
        return "hip_pos"
    if _CDNA_NEG_EXPR_RE.search(clean) and not _HIP_POS_MACRO_RE.search(clean):
        return "cdna_neg"
    if _WAVE32_ONLY_EXPR_RE.search(clean):
        return "cdna_neg"
    if _WAVE64_ONLY_EXPR_RE.search(clean):
        return "cdna_pos"
    if has_hip_pos and has_cuda:
        # `defined(GGML_USE_HIP) || __CUDA_ARCH__ >= 700` is true on HIP
        if has_or and not has_and:
            return "hip_pos"
        # `defined(__HIP_PLATFORM_AMD__) && __CUDA_ARCH__ >= 700` is false on HIP
        if has_and and not has_or:
            return "cuda_only"
        return "other"
    if has_hip_pos and not has_cuda:
        return "hip_pos"
    if _CDNA_POS_MACRO_RE.search(clean) and not has_cuda:
        return "cdna_pos"
    if has_cuda and not has_hip_pos:
        return "cuda_only"
    return "other"


def _find_cuda_only_lines(source: str, *, target: TargetArch = "all") -> set[int]:
    """Identify 1-indexed lines inside NVIDIA-only or non-target preprocessor branches.

    Tracks nested ``#ifdef __HIP_PLATFORM_AMD__``, project HIP guards
    (``USE_ROCM``, ``USE_AMD_ROCM``, ``BNB_HIP``, ``BUILD_HIP``, ``C10_HIP``),
    CDNA guards (``__GFX9__`` under ``--target cdna``), ``__CUDA_ARCH__``,
    ``#else``, and ``#endif`` blocks.
    """
    lines = source.split("\n")
    cuda_only: set[int] = set()
    # Stack entries: [kind, current_branch_is_cuda_only_or_excluded]
    stack: list[list[object]] = []
    skip_non_cdna = target in ("cdna", "all")

    i = 0
    n = len(lines)
    while i < n:
        start_lineno = i + 1
        raw_line = lines[i]
        stripped = raw_line.rstrip()
        combined = stripped
        end_i = i
        while combined.endswith("\\") and end_i + 1 < n:
            end_i += 1
            combined = combined[:-1] + " " + lines[end_i].rstrip()

        # Check active frames for lines spanning this directive
        if any(bool(frame[1]) for frame in stack):
            for ln in range(start_lineno, end_i + 2):
                cuda_only.add(ln)

        match = _PP_DIRECTIVE_RE.match(combined)
        if match:
            directive = match.group(1)
            rest = match.group(2)
            if directive in ("ifdef", "ifndef", "if"):
                kind = _classify_pp_condition(directive, rest)
                is_cuda = kind in ("hip_neg", "cuda_only") or (
                    kind == "cdna_neg" and skip_non_cdna
                )
                stack.append([kind, is_cuda])
            elif directive == "elif":
                if stack:
                    prev_kind = str(stack[-1][0])
                    kind = _classify_pp_condition("if", rest)
                    if kind == "hip_pos":
                        stack[-1] = ["hip_pos", False]
                    elif kind in ("hip_neg", "cuda_only"):
                        stack[-1][1] = True
                    elif kind == "cdna_pos":
                        stack[-1] = ["cdna_pos", False]
                    elif kind == "cdna_neg" and skip_non_cdna:
                        stack[-1] = ["cdna_neg", True]
                    elif prev_kind == "hip_pos" or (prev_kind == "cdna_pos" and skip_non_cdna):
                        stack[-1][1] = True
                    else:
                        stack[-1][1] = False
            elif directive == "else":
                if stack:
                    kind = str(stack[-1][0])
                    if kind == "hip_pos":
                        stack[-1][1] = True
                    elif kind in ("hip_neg", "cuda_only"):
                        stack[-1][1] = False
                    elif kind == "cdna_pos" and skip_non_cdna:
                        stack[-1][1] = True
                    elif kind == "cdna_neg" and skip_non_cdna:
                        stack[-1][1] = False
            elif directive == "endif" and stack:
                stack.pop()

        i = end_i + 1

    return cuda_only


def _find_pre_rocm7_lines(source: str) -> set[int]:
    """Identify 1-indexed lines explicitly guarded for ROCm < 7 compatibility."""
    lines = source.split("\n")
    guarded: set[int] = set()
    stack: list[list[object]] = []

    i = 0
    n = len(lines)
    while i < n:
        start_lineno = i + 1
        combined = lines[i].rstrip()
        end_i = i
        while combined.endswith("\\") and end_i + 1 < n:
            end_i += 1
            combined = combined[:-1] + " " + lines[end_i].rstrip()

        if any(bool(frame[1]) for frame in stack):
            for ln in range(start_lineno, end_i + 2):
                guarded.add(ln)

        match = _PP_DIRECTIVE_RE.match(combined)
        if match:
            directive = match.group(1)
            rest = _mask_cpp_comments_only(match.group(2)).strip()
            if directive in ("if", "ifdef", "ifndef"):
                if directive == "if" and _PRE_ROCM7_EXPR_RE.search(rest):
                    stack.append(["pre7", True])
                elif directive == "if" and _ROCM7_PLUS_EXPR_RE.search(rest):
                    stack.append(["rocm7plus", False])
                else:
                    stack.append(["other", False])
            elif directive == "elif" and stack:
                if _PRE_ROCM7_EXPR_RE.search(rest):
                    stack[-1] = ["pre7", True]
                elif _ROCM7_PLUS_EXPR_RE.search(rest):
                    stack[-1] = ["rocm7plus", False]
                else:
                    stack[-1] = ["other", False]
            elif directive == "else" and stack:
                kind = str(stack[-1][0])
                if kind == "pre7":
                    stack[-1][1] = False
                elif kind == "rocm7plus":
                    stack[-1][1] = True
            elif directive == "endif" and stack:
                stack.pop()

        i = end_i + 1

    return guarded


_DEVICE_FUNC_ATTR_RE = re.compile(r"\b(?:__global__|__device__)\b")
_GPU_IDENT_RE = re.compile(
    r"\b(?:threadIdx(?:\.[xyz])?|blockDim(?:\.[xyz])?|gridDim(?:\.[xyz])?|blockIdx(?:\.[xyz])?|"
    r"lane\w*|tid\w*|tidx|thid|warp\w*|wid|global_?id|local_?id|sub_?group\w*|"
    r"num_warps|nwarps|WARP_?SIZE|warpSize)\b",
    re.IGNORECASE,
)
_WARP_SIZE_GUARD_RE = re.compile(r"\bwarp_?[Ss]ize\s*(?:==|!=|>|<|>=|<=)")


def _find_device_scope_lines(
    source: str,
    code_only: str,
    *,
    parsed_tree: tuple[bytes, Any] | None = None,
) -> set[int]:
    """Return 1-indexed lines inside ``__global__`` or ``__device__`` functions."""
    device_lines: set[int] = set()

    # Pass 1: tree-sitter function_definition ranges
    if parsed_tree is not None:
        source_bytes, tree = parsed_tree
    else:
        parser = _get_tree_sitter_parser()
        if parser is not None:
            try:
                source_bytes = source.encode("utf-8")
                tree = parser.parse(source_bytes)
            except (UnicodeDecodeError, RuntimeError, TypeError, ValueError):
                source_bytes, tree = b"", None
        else:
            source_bytes, tree = b"", None

    if tree is not None:
        try:

            def _visit_fn(node) -> None:
                if node.type == "function_definition":
                    header_chunks: list[str] = []
                    for child in node.children:
                        if child.type == "compound_statement":
                            break
                        header_chunks.append(
                            source_bytes[child.start_byte:child.end_byte].decode(
                                "utf-8", errors="replace"
                            )
                        )
                    header = " ".join(header_chunks)
                    if _DEVICE_FUNC_ATTR_RE.search(header):
                        start_l = int(node.start_point.row) + 1
                        end_l = int(node.end_point.row) + 1
                        device_lines.update(range(start_l, end_l + 1))
                for child in node.children:
                    _visit_fn(child)

            _visit_fn(tree.root_node)
        except (UnicodeDecodeError, RuntimeError, TypeError, ValueError):
            pass

    # Pass 2: lightweight brace-depth fallback on comment/string-stripped source
    lines = code_only.split("\n")
    in_device_fn = False
    device_brace_depth = 0
    pending_device_header = False

    for lineno, line in enumerate(lines, start=1):
        if not in_device_fn:
            if _DEVICE_FUNC_ATTR_RE.search(line):
                pending_device_header = True
            if pending_device_header:
                if ";" in line and "{" not in line:
                    # Forward declaration only
                    pending_device_header = False
                    continue
                if "{" in line:
                    in_device_fn = True
                    pending_device_header = False
                    device_lines.add(lineno)
                    device_brace_depth = line.count("{") - line.count("}")
                    if device_brace_depth <= 0:
                        in_device_fn = False
                        device_brace_depth = 0
                    continue
        else:
            device_lines.add(lineno)
            device_brace_depth += line.count("{") - line.count("}")
            if device_brace_depth <= 0:
                in_device_fn = False
                device_brace_depth = 0

    return device_lines

