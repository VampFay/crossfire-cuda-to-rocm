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
_HIP_ALIAS_DEFINE_RE = re.compile(
    r"^\s*#\s*define\s+([A-Za-z_]\w*)\s+(?:hip|roc|miopen|rccl)\w*\b",
    re.MULTILINE | re.IGNORECASE,
)
_SIMPLE_INT_DEFINE_RE = re.compile(
    r"^\s*#\s*define\s+([A-Za-z_]\w*)\s+((?:0[xX][0-9A-Fa-f]+|\d+))[uUlL]*\s*(?://.*|/\*.*\*/)?$"
)

_HIP_DEFINED_MACROS: frozenset[str] = frozenset({
    "__HIP_PLATFORM_AMD__",
    "__HIP_PLATFORM_HCC__",
    "__HIP__",
    "__HIPCC__",
    "GGML_USE_HIP",
    "USE_ROCM",
    "USE_AMD_ROCM",
    "HAVE_HIP",
    "WITH_HIP",
    "BNB_HIP",
    "BUILD_HIP",
    "C10_HIP",
    "TORCH_USE_HIP",
    "ENABLE_HIP",
})
_CUDA_UNDEFINED_MACROS: frozenset[str] = frozenset({
    "__CUDA_ARCH__",
    "__CUDACC__",
    "__CUDACC_VER_MAJOR__",
    "__NVCC__",
    "CUDART_VERSION",
    "CUDA_VERSION",
    "GGML_CUDA_ARCH",
    "CP_ASYNC_AVAILABLE",
    "ASYNC_COPY_AVAILABLE",
    "PTX_AVAILABLE",
    "__libcuda_ptx_isa",
    "TMA_AVAILABLE",
    "CUDA_TENSOR_CORE_AVAILABLE",
})
_CDNA_MACRO_RE = re.compile(r"^(?:__GFX9__|__gfx9\w*__|IS_CDNA\w*)$")
_RDNA_MACRO_RE = re.compile(r"^(?:__GFX1[0-2]__|__gfx1[0-2]\w*__|IS_RDNA\w*)$")
_CUDA_MMA_MACRO_RE = re.compile(r"^(?!AMD_|HIP_|ROCM_|CDNA_|RDNA_)[A-Za-z0-9_]*_MMA_AVAILABLE$")
_CUDA_CC_CONST_RE = re.compile(r"^(?:GGML_)?CUDA_CC_([A-Z0-9_]+)$")
_CUDA_CC_VALUES: dict[str, int] = {
    "KEPLER": 300,
    "MAXWELL": 500,
    "PASCAL": 600,
    "DP4A": 610,
    "VOLTA": 700,
    "TURING": 750,
    "AMPERE": 800,
    "ADA_LOVELACE": 890,
    "ADA": 890,
    "HOPPER": 900,
    "BLACKWELL": 1000,
}

_PP_TOKEN_RE = re.compile(
    r"\s*(?:(\|\||&&|==|!=|<=|>=|<<|>>)"
    r"|(0[xX][0-9A-Fa-f]+[uUlL]*|\d+[uUlL]*)"
    r"|([A-Za-z_]\w*)"
    r"|([!~()+\-*/%<>&^|?:]))"
)


def _eval_macro_defined(name: str, target: TargetArch) -> int | None:
    """Return 1 (defined), 0 (undefined), or None (unknown) for ``defined(name)`` on HIP."""
    if name in ("__AMDGCN_WAVEFRONT_SIZE", "__AMDGCN_WAVEFRONT_SIZE__"):
        return 0
    if name in _HIP_DEFINED_MACROS:
        return 1
    if name in _CUDA_UNDEFINED_MACROS or _CUDA_MMA_MACRO_RE.match(name):
        return 0
    if _CDNA_MACRO_RE.match(name):
        return 1 if target in ("cdna", "all") else 0
    if _RDNA_MACRO_RE.match(name):
        return 0 if target in ("cdna", "all") else 1
    return None


def _eval_macro_value(
    name: str,
    target: TargetArch,
    file_defines: dict[str, int] | None = None,
) -> int | None:
    """Return integer value of a preprocessor macro on HIP, or None if unknown."""
    if name in ("__AMDGCN_WAVEFRONT_SIZE", "__AMDGCN_WAVEFRONT_SIZE__"):
        return 0
    defined = _eval_macro_defined(name, target)
    if defined is not None:
        return defined
    if file_defines and name in file_defines:
        return file_defines[name]
    cc_match = _CUDA_CC_CONST_RE.match(name)
    if cc_match:
        return _CUDA_CC_VALUES.get(cc_match.group(1), 500)
    return None


def _to_tribool(val: int | None) -> bool | None:
    return None if val is None else (val != 0)


class _PPExprParser:
    """Three-valued (True / False / Unknown) recursive-descent C preprocessor `#if` evaluator.

    Follows C preprocessor semantics on HIP: known HIP/AMD macros are defined,
    known CUDA-only macros evaluate to 0, and unknown project macros evaluate to
    ``None`` (unknown) with Kleene three-valued logic so callers fail open.
    """

    def __init__(
        self,
        tokens: list[tuple[str, str]],
        *,
        target: TargetArch,
        file_defines: dict[str, int] | None = None,
    ) -> None:
        self.tokens = tokens
        self.pos = 0
        self.target = target
        self.file_defines = file_defines

    def _peek(self) -> tuple[str, str] | None:
        if self.pos < len(self.tokens):
            return self.tokens[self.pos]
        return None

    def _consume(self) -> tuple[str, str]:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def _match_op(self, *ops: str) -> str | None:
        tok = self._peek()
        if tok is not None and tok[0] == "OP" and tok[1] in ops:
            self.pos += 1
            return tok[1]
        return None

    def parse(self) -> int | None:
        val = self._parse_ternary()
        if self.pos != len(self.tokens):
            return None
        return val

    def _parse_ternary(self) -> int | None:
        cond = self._parse_or()
        if self._match_op("?"):
            t_val = self._parse_ternary()
            if not self._match_op(":"):
                return None
            f_val = self._parse_ternary()
            cb = _to_tribool(cond)
            if cb is True:
                return t_val
            if cb is False:
                return f_val
            return t_val if (t_val is not None and t_val == f_val) else None
        return cond

    def _parse_or(self) -> int | None:
        left = self._parse_and()
        while self._match_op("||"):
            right = self._parse_and()
            lb, rb = _to_tribool(left), _to_tribool(right)
            if lb is True or rb is True:
                left = 1
            elif lb is False and rb is False:
                left = 0
            else:
                left = None
        return left

    def _parse_and(self) -> int | None:
        left = self._parse_bitor()
        while self._match_op("&&"):
            right = self._parse_bitor()
            lb, rb = _to_tribool(left), _to_tribool(right)
            if lb is False or rb is False:
                left = 0
            elif lb is True and rb is True:
                left = 1
            else:
                left = None
        return left

    def _parse_bitor(self) -> int | None:
        left = self._parse_bitxor()
        while self._match_op("|"):
            right = self._parse_bitxor()
            left = (left | right) if (left is not None and right is not None) else None
        return left

    def _parse_bitxor(self) -> int | None:
        left = self._parse_bitand()
        while self._match_op("^"):
            right = self._parse_bitand()
            left = (left ^ right) if (left is not None and right is not None) else None
        return left

    def _parse_bitand(self) -> int | None:
        left = self._parse_eq()
        while self._match_op("&"):
            right = self._parse_eq()
            left = (left & right) if (left is not None and right is not None) else None
        return left

    def _parse_eq(self) -> int | None:
        left = self._parse_rel()
        while True:
            op = self._match_op("==", "!=")
            if not op:
                break
            right = self._parse_rel()
            if left is None or right is None:
                left = None
            elif op == "==":
                left = 1 if left == right else 0
            else:
                left = 1 if left != right else 0
        return left

    def _parse_rel(self) -> int | None:
        left = self._parse_shift()
        while True:
            op = self._match_op("<", "<=", ">", ">=")
            if not op:
                break
            right = self._parse_shift()
            if left is None or right is None:
                left = None
            elif op == "<":
                left = 1 if left < right else 0
            elif op == "<=":
                left = 1 if left <= right else 0
            elif op == ">":
                left = 1 if left > right else 0
            else:
                left = 1 if left >= right else 0
        return left

    def _parse_shift(self) -> int | None:
        left = self._parse_add()
        while True:
            op = self._match_op("<<", ">>")
            if not op:
                break
            right = self._parse_add()
            if left is None or right is None or right < 0 or right > 63:
                left = None
            elif op == "<<":
                left = left << right
            else:
                left = left >> right
        return left

    def _parse_add(self) -> int | None:
        left = self._parse_mul()
        while True:
            op = self._match_op("+", "-")
            if not op:
                break
            right = self._parse_mul()
            if left is None or right is None:
                left = None
            elif op == "+":
                left = left + right
            else:
                left = left - right
        return left

    def _parse_mul(self) -> int | None:
        left = self._parse_unary()
        while True:
            op = self._match_op("*", "/", "%")
            if not op:
                break
            right = self._parse_unary()
            if left is None or right is None:
                left = None
            elif op == "*":
                left = left * right
            elif right == 0:
                left = None
            elif op == "/":
                left = int(left / right)
            else:
                left = left % right
        return left

    def _parse_unary(self) -> int | None:
        op = self._match_op("!", "~", "+", "-")
        if op:
            operand = self._parse_unary()
            if operand is None:
                return None
            if op == "!":
                return 0 if operand != 0 else 1
            if op == "~":
                return ~operand
            if op == "-":
                return -operand
            return +operand
        return self._parse_primary()

    def _parse_primary(self) -> int | None:
        tok = self._peek()
        if tok is None:
            return None
        kind, text = tok
        if kind == "OP" and text == "(":
            self._consume()
            val = self._parse_ternary()
            if not self._match_op(")"):
                return None
            return val
        if kind == "NUM":
            self._consume()
            cleaned = text.rstrip("uUlL")
            try:
                return int(cleaned, 0)
            except ValueError:
                return None
        if kind == "IDENT":
            self._consume()
            if text == "defined":
                if self._match_op("("):
                    ident = self._peek()
                    if ident is None or ident[0] != "IDENT":
                        return None
                    name = self._consume()[1]
                    if not self._match_op(")"):
                        return None
                    return _eval_macro_defined(name, self.target)
                ident = self._peek()
                if ident is None or ident[0] != "IDENT":
                    return None
                name = self._consume()[1]
                return _eval_macro_defined(name, self.target)
            # Function-like macro invocation (e.g. HAS_FEATURE(x)): skip args -> Unknown
            if self._match_op("("):
                depth = 1
                while depth > 0 and self._peek() is not None:
                    t = self._consume()
                    if t[0] == "OP" and t[1] == "(":
                        depth += 1
                    elif t[0] == "OP" and t[1] == ")":
                        depth -= 1
                return None
            return _eval_macro_value(text, self.target, self.file_defines)
        return None


def _eval_pp_expr(
    expr: str,
    *,
    target: TargetArch = "all",
    file_defines: dict[str, int] | None = None,
) -> bool | None:
    """Evaluate a C preprocessor `#if` / `#elif` expression under HIP semantics.

    Returns ``True`` (definitely active on HIP), ``False`` (definitely inactive
    on HIP), or ``None`` (unknown — callers should keep the branch live).
    """
    clean = _mask_cpp_comments_only(expr).strip()
    if not clean:
        return None
    tokens: list[tuple[str, str]] = []
    pos = 0
    n = len(clean)
    while pos < n:
        if clean[pos].isspace():
            pos += 1
            continue
        m = _PP_TOKEN_RE.match(clean, pos)
        if m is None:
            return None
        if m.group(1):
            tokens.append(("OP", m.group(1)))
        elif m.group(2):
            tokens.append(("NUM", m.group(2)))
        elif m.group(3):
            tokens.append(("IDENT", m.group(3)))
        elif m.group(4):
            tokens.append(("OP", m.group(4)))
        pos = m.end()
    if not tokens:
        return None
    val = _PPExprParser(tokens, target=target, file_defines=file_defines).parse()
    return _to_tribool(val)


def _classify_pp_condition(directive: str, rest: str) -> str:
    """Backward-compatible wrapper classifying a `#if`/`#ifdef`/`#ifndef` via 3-valued eval."""
    if directive == "ifdef":
        ident_m = re.match(r"\s*([A-Za-z_]\w*)", _mask_cpp_comments_only(rest))
        val = _to_tribool(_eval_macro_defined(ident_m.group(1), "cdna")) if ident_m else None
    elif directive == "ifndef":
        ident_m = re.match(r"\s*([A-Za-z_]\w*)", _mask_cpp_comments_only(rest))
        d = _to_tribool(_eval_macro_defined(ident_m.group(1), "cdna")) if ident_m else None
        val = None if d is None else (not d)
    else:
        val = _eval_pp_expr(rest, target="cdna")
    if val is True:
        return "hip_pos"
    if val is False:
        return "cuda_only"
    return "other"


def _find_cuda_only_lines(source: str, *, target: TargetArch = "all") -> set[int]:
    """Identify 1-indexed lines inside preprocessor branches inactive on HIP/target.

    Evaluates ``#if`` / ``#elif`` / ``#ifdef`` / ``#ifndef`` / ``#else`` / ``#endif``
    using three-valued logic (True / False / Unknown). Only branches that evaluate
    to ``False`` are masked; ``True`` and ``Unknown`` branches remain live (fail-open).
    """
    lines = source.split("\n")
    cuda_only: set[int] = set()
    # Stack entries: [any_branch_definitely_true, current_branch_is_masked]
    stack: list[list[bool]] = []
    file_defines: dict[str, int] = {}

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

        in_masked = any(frame[1] for frame in stack)
        if in_masked:
            for ln in range(start_lineno, end_i + 2):
                cuda_only.add(ln)

        if not in_masked and all(frame[0] for frame in stack):
            def_m = _SIMPLE_INT_DEFINE_RE.match(combined)
            if def_m:
                d_name, d_val = def_m.group(1), def_m.group(2)
                if _eval_macro_defined(d_name, target) is None:
                    try:
                        file_defines[d_name] = int(d_val, 0)
                    except ValueError:
                        pass

        match = _PP_DIRECTIVE_RE.match(combined)
        if match:
            directive = match.group(1)
            rest = match.group(2)
            if directive == "ifdef":
                ident_m = re.match(r"\s*([A-Za-z_]\w*)", _mask_cpp_comments_only(rest))
                val = _to_tribool(_eval_macro_defined(ident_m.group(1), target)) if ident_m else None
                stack.append([val is True, val is False])
            elif directive == "ifndef":
                ident_m = re.match(r"\s*([A-Za-z_]\w*)", _mask_cpp_comments_only(rest))
                d = _to_tribool(_eval_macro_defined(ident_m.group(1), target)) if ident_m else None
                val = None if d is None else (not d)
                stack.append([val is True, val is False])
            elif directive == "if":
                val = _eval_pp_expr(rest, target=target, file_defines=file_defines)
                stack.append([val is True, val is False])
            elif directive == "elif" and stack:
                if stack[-1][0]:
                    # A prior branch was definitely true -> this elif is dead
                    stack[-1][1] = True
                else:
                    val = _eval_pp_expr(rest, target=target, file_defines=file_defines)
                    if val is True:
                        stack[-1][0] = True
                        stack[-1][1] = False
                    elif val is False:
                        stack[-1][1] = True
                    else:
                        stack[-1][1] = False
            elif directive == "else" and stack:
                # Masked iff a prior branch was definitely true; fail-open otherwise
                stack[-1][1] = stack[-1][0]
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

