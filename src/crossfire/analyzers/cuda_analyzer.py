"""
CUDA static analyzer with tree-sitter AST parsing + regex fallback.

Uses tree-sitter for robust C/C++ parsing when available, falls back to
regex patterns for environments where tree-sitter is not installed.
This dual approach gives us:
- Accurate AST-based detection in production (Docker container)
- Graceful degradation in dev environments without tree-sitter
"""
from __future__ import annotations

import re

from loguru import logger

from crossfire.schemas import AnalysisResult, TranslationPattern

# ============================================================
# Tree-sitter setup (lazy — only loads if available)
# ============================================================

_ts_parser = None
_ts_available = False

def _init_tree_sitter():
    """Initialize tree-sitter parser. Sets _ts_available flag."""
    global _ts_parser, _ts_available
    if _ts_available:
        return

    try:
        import tree_sitter
        import tree_sitter_cpp as ts_cpp

        language = tree_sitter.Language(ts_cpp.language())
        _ts_parser = tree_sitter.Parser(language)
        _ts_available = True
        logger.debug("Tree-sitter C/C++ parser initialized")
    except ImportError:
        logger.debug("tree-sitter not available, using regex-only analysis")
        _ts_available = False
    except (OSError, RuntimeError, TypeError, ValueError) as e:
        logger.warning(f"Tree-sitter init failed: {e}, using regex-only")
        _ts_available = False


# ============================================================
# Regex patterns (used for both regex-only mode and AST augmentation)
# ============================================================

KERNEL_PATTERN = re.compile(r"__global__\s+\w+\s+(\w+)\s*\(", re.MULTILINE)
SHARED_MEMORY_PATTERN = re.compile(r"__shared__\s+", re.MULTILINE)
WARP_SHUFFLE_PATTERN = re.compile(r"__shfl_(?:down|up|xor|idx)_sync\s*\(", re.MULTILINE)
WARP_REDUCE_PATTERN = re.compile(r"(?:__(?:any|all|ballot)_sync|__activemask)\s*\(", re.MULTILINE)

CUBLAS_PATTERN = re.compile(
    r"\bcublas(?:Handle_t|Create|Destroy|Sgemm|Dgemm|Gemv|Gemm|Axpy|Copy|Scal|SetMatrix|GetMatrix|SetVector|GetVector)\b",
    re.MULTILINE,
)
CUDNN_PATTERN = re.compile(
    r"\bcudnn(?:Handle_t|Create|Destroy|SetTensor4dDescriptor|SetConvolution2dDescriptor|ActivationDescriptor|ConvolutionForward|PoolingForward|BatchNormalizationForwardTraining|BatchNormalizationForwardInference)\b",
    re.MULTILINE,
)
THRUST_PATTERN = re.compile(
    r"\bthrust::(?:device_vector|host_vector|reduce|sort|copy|fill|sequence|gather|scatter|transform|unique)\b",
    re.MULTILINE,
)
TRITON_PATTERN = re.compile(r"@\s*triton\.jit\b", re.MULTILINE)
PYTORCH_EXT_PATTERN = re.compile(
    r"\b(?:PYBIND11_MODULE|TORCH_LIBRARY|torch::Tensor|torch::cuda|ATen::cuda)\b",
    re.MULTILINE,
)
STREAMS_PATTERN = re.compile(r"\bcudaStream(?:Create|Destroy|Synchronize|WaitEvent)\b", re.MULTILINE)
EVENTS_PATTERN = re.compile(r"\bcudaEvent(?:Create|Destroy|Record|Synchronize|ElapsedTime)\b", re.MULTILINE)

CUDAMALLOC_PATTERN = re.compile(r"\bcudaMalloc\s*\(", re.MULTILINE)
CUDAFREE_PATTERN = re.compile(r"\bcudaFree\s*\(", re.MULTILINE)
CUDAMEMCPY_PATTERN = re.compile(r"\bcudaMemcpy\s*\(", re.MULTILINE)
KERNEL_LAUNCH_PATTERN = re.compile(r"(\w+)\s*<<<\s*[^>]+>\s*>>\s*\(", re.MULTILINE)
SYNC_PATTERN = re.compile(r"\bcudaDeviceSynchronize\s*\(", re.MULTILINE)

INCLUDE_PATTERN = re.compile(r'#\s*include\s+["<]([^>"]+)[>"]', re.MULTILINE)


# ============================================================
# Comment / string stripping for regex fallback
# ============================================================

_SKIP_AST_TYPES = frozenset({
    "comment",
    "string_literal",
    "raw_string_literal",
    "char_literal",
})

_WARP_PRIMITIVE_NAMES = frozenset({
    "__any_sync",
    "__all_sync",
    "__ballot_sync",
    "__activemask",
})


def _strip_cpp_comments_and_strings(source: str) -> str:
    """Replace C/C++ comments and string/char literals with spaces, preserving newlines."""
    out: list[str] = []
    n = len(source)
    i = 0
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        # Line comment
        if ch == "/" and nxt == "/":
            out.append("  ")
            i += 2
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
            continue

        # Block comment
        if ch == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i < n:
                if source[i] == "*" and i + 1 < n and source[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    break
                out.append("\n" if source[i] == "\n" else " ")
                i += 1
            continue

        # C++11 raw string literal R"delim(...)delim"
        if ch == "R" and nxt == '"':
            j = i + 2
            while j < n and source[j] not in ("(", "\\", "\n", " "):
                j += 1
            if j < n and source[j] == "(":
                delim = source[i + 2 : j]
                end_marker = ")" + delim + '"'
                out.extend(" " for _ in range(j - i + 1))
                i = j + 1
                while i < n:
                    if source.startswith(end_marker, i):
                        out.extend(" " for _ in end_marker)
                        i += len(end_marker)
                        break
                    out.append("\n" if source[i] == "\n" else " ")
                    i += 1
                continue

        # Normal string or char literal
        if ch in ('"', "'"):
            quote = ch
            out.append(" ")
            i += 1
            while i < n:
                c = source[i]
                if c == "\\":
                    out.append(" ")
                    if i + 1 < n:
                        out.append("\n" if source[i + 1] == "\n" else " ")
                        i += 2
                    else:
                        i += 1
                    continue
                out.append("\n" if c == "\n" else " ")
                i += 1
                if c == quote:
                    break
            continue

        out.append(ch)
        i += 1

    return "".join(out)


# ============================================================
# Tree-sitter AST analysis
# ============================================================

def _analyze_with_tree_sitter(source: str) -> dict:
    """Analyze CUDA source using tree-sitter AST.

    Returns dict with:
        - kernel_count: number of __global__ functions
        - has_shared_memory: bool
        - has_warp_primitives: bool
        - function_names: list of all function names
        - call_expressions: list of all function calls
    """
    _init_tree_sitter()

    if not _ts_available:
        return {}

    result = {
        "kernel_count": 0,
        "has_shared_memory": False,
        "has_warp_primitives": False,
        "function_names": [],
        "call_expressions": [],
    }

    try:
        source_bytes = source.encode("utf-8")
        tree = _ts_parser.parse(source_bytes)
        root = tree.root_node

        def _node_text(node) -> str:
            return source_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="replace")

        def _has_token(node, predicate) -> bool:
            if node.type in _SKIP_AST_TYPES:
                return False
            if node.child_count == 0:
                return predicate(_node_text(node))
            return any(_has_token(child, predicate) for child in node.children)

        def _find_func_declarator(node):
            for child in node.children:
                if child.type == "function_declarator":
                    return child
                if child.type in ("pointer_declarator", "reference_declarator"):
                    nested = _find_func_declarator(child)
                    if nested is not None:
                        return nested
            return None

        def visit(node):
            if node.type in _SKIP_AST_TYPES:
                return

            # Function definitions
            if node.type == "function_definition":
                decl_node = _find_func_declarator(node)
                if decl_node is not None:
                    for decl in decl_node.children:
                        if decl.type in ("identifier", "field_identifier", "qualified_identifier"):
                            result["function_names"].append(_node_text(decl))
                            break

                # Check for __global__ qualifier in function header (never inside body/comments/strings)
                has_global = any(
                    _has_token(child, lambda tok: tok == "__global__")
                    for child in node.children
                    if child.type != "compound_statement"
                )
                if not has_global and node.prev_named_sibling is not None:
                    prev = node.prev_named_sibling
                    if prev.type in ("declaration", "ERROR") and (
                        _has_token(prev, lambda tok: tok == "__global__")
                        and _has_token(prev, lambda tok: tok == "__launch_bounds__")
                    ):
                        has_global = True
                if has_global:
                    result["kernel_count"] += 1

            # Call expressions
            elif node.type == "call_expression":
                for child in node.children:
                    if child.type == "identifier":
                        result["call_expressions"].append(_node_text(child))

            # Leaf tokens (outside comments/strings) for shared memory & warp primitives
            if node.child_count == 0:
                tok = _node_text(node)
                if tok == "__shared__":
                    result["has_shared_memory"] = True
                elif tok.startswith("__shfl_") or tok in _WARP_PRIMITIVE_NAMES:
                    result["has_warp_primitives"] = True

            # Recurse
            for child in node.children:
                visit(child)

        visit(root)

    except (UnicodeDecodeError, RuntimeError, TypeError, ValueError) as e:
        logger.warning(f"Tree-sitter parse failed: {e}, falling back to regex")
        return {}

    return result


# ============================================================
# Library call detector
# ============================================================

def _detect_library_calls(source: str, ts_calls: list[str] | None = None) -> list[str]:
    """Detect all CUDA library calls in the source."""
    calls: set[str] = set()

    # From tree-sitter (more accurate)
    if ts_calls:
        for call in ts_calls:
            if call.startswith(("cublas", "cudnn", "thrust")):
                calls.add(call)

    # From regex (catches what tree-sitter might miss)
    for m in CUBLAS_PATTERN.finditer(source):
        calls.add(m.group(0))
    for m in CUDNN_PATTERN.finditer(source):
        calls.add(m.group(0))
    for m in THRUST_PATTERN.finditer(source):
        calls.add(m.group(0))

    return sorted(calls)


# ============================================================
# Difficulty scorer
# ============================================================

def _compute_difficulty(
    patterns: list[TranslationPattern],
    kernel_count: int,
    has_shared_memory: bool,
    has_warp_primitives: bool,
    library_calls: list[str],
) -> float:
    """Compute a difficulty score in [0, 1]."""
    score = 0.1

    if kernel_count > 0:
        score += 0.2
    if kernel_count > 1:
        score += 0.05 * (kernel_count - 1)

    if has_shared_memory:
        score += 0.15

    if has_warp_primitives:
        score += 0.25

    pattern_set = set(patterns)
    if TranslationPattern.CUDNN in pattern_set:
        score += 0.3
    if TranslationPattern.TRITON in pattern_set:
        score += 0.3
    if TranslationPattern.CUBLAS in pattern_set:
        score += 0.1
    if TranslationPattern.THRUST in pattern_set:
        score += 0.1
    if TranslationPattern.PYTORCH_EXTENSION in pattern_set:
        score += 0.1

    return min(score, 1.0)


# ============================================================
# Include extraction
# ============================================================

def _extract_includes(source: str) -> list[str]:
    """Extract local #include dependencies (not system headers)."""
    deps: list[str] = []
    for m in INCLUDE_PATTERN.finditer(source):
        header = m.group(1)
        # Only include local headers (in quotes) or .cuh/.h files
        if header.endswith((".cuh", ".h", ".hpp")):
            # Exclude system/library headers
            system_prefixes = ("cuda", "cublas", "cudnn", "thrust", "stdio", "stdlib",
                             "math", "string", "vector", "algorithm", "iostream",
                             "stdint", "stddef", "assert", "ctype", "time")
            if not any(header.startswith(p) for p in system_prefixes):
                deps.append(header)
    return deps


# ============================================================
# Main analyzer
# ============================================================

class CudaAnalyzer:
    """Static analyzer for CUDA source code.

    Uses tree-sitter for AST-based analysis when available, falls back
    to regex patterns otherwise. The two approaches are complementary:
    tree-sitter gives accurate function/call detection, regex catches
    preprocessor directives and string patterns that tree-sitter misses.
    """

    def analyze(self, source: str, filename: str = "input.cu") -> AnalysisResult:
        """Analyze CUDA source and return structured analysis.

        Args:
            source: CUDA source code as string.
            filename: Original filename (for context).

        Returns:
            AnalysisResult with patterns, difficulty score, and metadata.
        """
        logger.debug(f"Analyzing {filename}: {len(source)} chars (tree-sitter: {_ts_available or 'pending'})")

        # Run tree-sitter analysis (populates kernel_count, has_shared_memory, etc.)
        ts_result = _analyze_with_tree_sitter(source)
        ts_calls = ts_result.get("call_expressions", [])

        # Detect patterns (use tree-sitter data where available, regex as backup)
        patterns: list[TranslationPattern] = []
        use_ts = bool(ts_result)

        if use_ts:
            kernel_count = ts_result["kernel_count"]
            has_shared_memory = ts_result["has_shared_memory"]
            has_warp_primitives = ts_result["has_warp_primitives"]
        else:
            stripped = _strip_cpp_comments_and_strings(source)
            kernel_count = len(list(KERNEL_PATTERN.finditer(stripped)))
            has_shared_memory = bool(SHARED_MEMORY_PATTERN.search(stripped))
            has_warp_primitives = bool(
                WARP_SHUFFLE_PATTERN.search(stripped) or WARP_REDUCE_PATTERN.search(stripped)
            )

        if kernel_count > 0:
            patterns.append(TranslationPattern.KERNEL)
        if has_shared_memory:
            patterns.append(TranslationPattern.SHARED_MEMORY)
        if has_warp_primitives:
            patterns.append(TranslationPattern.WARP_SHUFFLE)

        if CUBLAS_PATTERN.search(source):
            patterns.append(TranslationPattern.CUBLAS)

        if CUDNN_PATTERN.search(source):
            patterns.append(TranslationPattern.CUDNN)

        if THRUST_PATTERN.search(source):
            patterns.append(TranslationPattern.THRUST)

        if TRITON_PATTERN.search(source):
            patterns.append(TranslationPattern.TRITON)

        if PYTORCH_EXT_PATTERN.search(source):
            patterns.append(TranslationPattern.PYTORCH_EXTENSION)

        if STREAMS_PATTERN.search(source):
            patterns.append(TranslationPattern.STREAMS)

        if EVENTS_PATTERN.search(source):
            patterns.append(TranslationPattern.EVENTS)

        # Detect library calls
        library_calls = _detect_library_calls(source, ts_calls)

        # Compute difficulty
        difficulty = _compute_difficulty(
            patterns=patterns,
            kernel_count=kernel_count,
            has_shared_memory=has_shared_memory,
            has_warp_primitives=has_warp_primitives,
            library_calls=library_calls,
        )

        # File dependencies
        deps = _extract_includes(source)

        # Build notes
        notes_parts = []
        if kernel_count > 0:
            notes_parts.append(f"{kernel_count} kernel(s)")
        if has_shared_memory:
            notes_parts.append("uses shared memory")
        if has_warp_primitives:
            notes_parts.append("uses warp primitives")
        if library_calls:
            notes_parts.append(f"library calls: {', '.join(library_calls[:3])}")
        analyzer_method = "tree-sitter+regex" if ts_result else "regex-only"
        notes_parts.append(f"analyzed via {analyzer_method}")
        notes = "; ".join(notes_parts) if notes_parts else "simple syntactic translation"

        result = AnalysisResult(
            patterns=patterns,
            difficulty_score=difficulty,
            kernel_count=kernel_count,
            has_shared_memory=has_shared_memory,
            has_warp_primitives=has_warp_primitives,
            library_calls=library_calls,
            file_dependencies=deps,
            notes=notes,
        )

        logger.debug(f"Analysis result: {result.notes}, difficulty={difficulty:.2f}")
        return result


# ============================================================
# Convenience function
# ============================================================

def analyze_cuda(source: str, filename: str = "input.cu") -> AnalysisResult:
    """Analyze CUDA source (module-level convenience function)."""
    return CudaAnalyzer().analyze(source, filename)
