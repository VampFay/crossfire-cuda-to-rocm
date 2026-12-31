# Changelog

All notable changes to `crossfire-rocm` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.1.1] - 2026-12-31

### Fixed
- **Pre-commit hook CUDA matching (`.pre-commit-hooks.yaml`)**: Removed `types_or: [c++, c]`, which excluded `.cu` and `.cuh` files (tagged `cuda` by `identify`), so the hook now audits all CUDA/HIP/C++ files matching `files:`.
- **Wave32 mask compile error (`CF-W64-002`)**: Removed `CF-W64-002` from CDNA-only suppression so 32-bit masks in `*_sync` warp intrinsics (`__ballot_sync(0xffffffff, ...)`, etc.) fail on `--arch gfx1250`, `gfx1100`, and `--target rdna` as well as Wave64 targets.
- **CPU inline assembly false positives (`CF-PTX-001`)**: Scoped `CF-PTX-001` to GPU source files, CUDA/HIP-marked files, or explicit PTX opcodes so x86/ARM host inline assembly in C/C++ projects (e.g. Redis, SQLite) produces zero PTX false errors.
- **Valid HIP guard accepted (`CF-HIP-001`)**: Stopped rejecting `#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)` before `#include <hip/hip_runtime.h>` because `__HIPCC__` is compiler-predefined.
- **Lean-core UX (`cli.py`)**: `crossfire port`, `verify`, and `serve` now exit cleanly with an actionable `pip install 'crossfire-rocm[agent]'` / `[server]` hint instead of a raw `ModuleNotFoundError` traceback when optional extras are absent.
- **Release & docs hygiene**: Updated `README.md` Action and pre-commit pins from `v1.0.2` to `v1.1.1`, and gated `.github/workflows/publish.yml` on `ruff`, dependency sync, and full `pytest` before uploading to PyPI.

## [1.1.0] - 2026-12-30

### Changed
- **Lean 2-dependency core (`pyproject.toml`)**: Trimmed base dependencies to `tree-sitter` and `tree-sitter-cpp` (moving 9 LLM/agent dependencies to `[agent]`).

### Added
- **Per-architecture `--arch` resolution**: Added `--arch gfx942,gfx1250` mapping across CDNA 1–4 (`Wave64`) and RDNA / CDNA 5 (`Wave32`).
- **AMD MOAT guard rule (`CF-HIP-001`)**: Flags `__HIP_PLATFORM_AMD__` checked before `#include <hip/hip_runtime.h>`.

### Fixed
- **Preprocessor `#ifndef` silent-pass fix (`masking.py`)**: Stopped recording `#define` directives inside inactive `#ifndef` branches.

## [1.0.3] - 2026-12-30

### Fixed
- **P0 static-auditor soundness**: Expanded scanned C++/HIP extensions, removed silent header downgrade, added fail-closed `CF-SCAN-001` (exit `4`) on read/parse/empty-scan errors, treated `__AMDGCN_WAVEFRONT_SIZE` as undefined unless provided, and caught `uint`/suffix/`-1` warp masks.
- **GitHub Action hardening (`action.yml`)**: Installed from `$GITHUB_ACTION_PATH` instead of `pip install .`, unified file globs, and preserved exit code `4`.
- **Documentation accuracy**: Updated CDNA 1–4 (`Wave64`) vs. CDNA 5 / RDNA (`Wave32`) framing and removed unbacked precision claims.

## [1.0.2] - 2026-12-24

### Added
- **Build-aware `--compile-commands` gating**: Parses `compile_commands.json` (preferring HIP/ROCm entries when both HIP and `nvcc` exist) and transitively resolves live-included headers via `-I`/`-isystem`.
- **Zero-setup header reachability downgrade**: Multi-file directory scans without `compile_commands.json` downgrade `error` findings in headers whose live inclusion cannot be confirmed to `warning` with an explicit reachability note.
- **Wave64 coverage**: Closed indirect 32-bit mask variable/macro miss (`CF-W64-002`) and bit-shift shuffle loop miss (`CF-W64-004` for `1 << i` with `i < 5` / `<= 4`).
- **Out-of-sample precision audit**: Published the frozen `v1.0.1` 100-error manual audit across 5 untouched public CUDA repos in `README.md` and `benchmarks/BENCHMARKS.md`.

### Changed
- Tightened `CF-W64-001` (downgraded 1D `__shared__ T buf[32]` to `warning`; skipped non-warp data alignment and matrix tile dimension constants).
- Grouped `CF-CDNA-001` findings to one representative finding per enclosing function/scope.
- Added `__libcuda_ptx_isa`, `PTX_AVAILABLE`, and `ASYNC_COPY_AVAILABLE` to CUDA-only guard macros.
- Removed duplicate `.github/actions/audit/action.yml` in favor of root Marketplace `action.yml`.

## [1.0.1] - 2026-12-24

### Fixed
- **3-valued C preprocessor `#if` evaluator (`analyzers/wave64/masking.py`)**: Replaced regex guard heuristics with a recursive-descent 3-valued (`True`/`False`/`Unknown`) `#if` expression evaluator that treats undefined CUDA macros (`__CUDA_ARCH__`, `CUDART_VERSION`, `*_MMA_AVAILABLE`) as `0`, HIP macros as `1`, and fails open on unknown conditions so live HIP code inside compound/negated `#if` guards is never skipped.
- **Bit-packing false-positive suppression & qualified advice (`analyzers/wave64/ast_checks.py`, `rules.py`)**: Stopped flagging valid 32-bit bitset/bit-packing idioms (`out[tid / 32] |= 1u << (tid % 32)`, `atomicOr`, etc.) in `CF-W64-001` and `CF-W64-006`, and qualified `warpSize` / `1ULL` remediation text to preserve literal `32` for 32-bit word packing.
- **Usage-based `= 32` constants, signed ballot masks & `while` shuffle loops (`analyzers/wave64/ast_checks.py`)**: Flagged any `= 32` constant/macro used in warp/lane math or `__shfl*` bounds regardless of identifier name (while keeping tile sizes and bit-packing constants clean), caught signed `int`/`int32_t` storing `__ballot*`/`__activemask()` (`CF-W64-003`), and extended `CF-W64-004` to `< 32` / `<= 16` / `<= 31` `for`, `while`, and `do-while` shuffle loops.
- **Advisory pre-compile static checks surfaced end-to-end (`agents/nodes.py`, `agents/graph.py`, `schemas.py`, `cli.py`)**: Made pre-compile Wave64 checks strictly non-blocking so `hipcc` always runs, tagged advisories `"unverified": true`, and surfaced `static_advisories` in `TranslationResult` (API/WebSocket) and `crossfire port` CLI output.
- **CLI exit codes (`cli.py`)**: `crossfire port --no-sandbox` now exits `2` on missing remote provider credentials before RAG initialization, and `crossfire verify` exits `3` when the Docker ROCm sandbox is unavailable.
- **Documentation & refreshed OSS sweep (`README.md`, `benchmarks/BENCHMARKS.md`, `benchmarks/oss_audit_results.json`)**: Refreshed 10-repo OSS benchmark sweep (`1,792` files, `522,021` LOC, `1,159` CDNA / `594` RDNA findings; 5-repo subtotal `1,080` findings in `20.10s`, with `llama.cpp` dropping from `130` to `61` findings) and labeled the `50/50` audit figure explicitly as in-sample post-fix precision.

## [1.0.0] - 2026-12-23

### Fixed
- Guarded symlinked directories in `wave64_auditor.audit_path()` so external or broken directory symlinks no longer raise `ValueError`.
- Packaged curated ROCm RAG chunks under `crossfire.rag.corpus` so `RAGRetriever._auto_populate()` works both in-repo and from installed PyPI wheels.
- Removed syntax-breaking inline `# TODO` injection in `build_migrator.migrate_setup_py()` for single-line `extra_compile_args` dicts.
- Scoped `migration.planner.inventory_repository()` directory exclusion checks to repo-relative path segments so checkouts under hidden or `build/` parent paths are not skipped.
- Injected CDNA static audit guidance into `crossfire port --no-sandbox` and restored `ALLOW_STUB_SANDBOX` / `PYTORCH_ROCM_ARCH` environment state in `cli.py`.
- Replaced `.replace(".cu", ".hip")` with `Path(...).with_suffix(".hip").name` in `agents/nodes.py` and `migration/hipify_adapter.py`.
- Declared `langchain-core>=0.3.0` explicitly in `pyproject.toml` for LangGraph `RunnableConfig` runtime injection.
- Updated `Makefile` `install`, `rag`, and `baselines` targets to use editable package installation and `PYTHONPATH=src`.

## [1.0.0rc1] - 2026-12-19

### Added
- **16-rule Wave64 / CDNA / RDNA static auditor** (`crossfire.analyzers.wave64_auditor`): deterministic tree-sitter AST + regex rule engine covering `CF-W64-001`..`007`, `CF-CDNA-001`, `CF-ARCH-001`, `CF-FP8-001`, `CF-ROCM-001`, `CF-ATTR-001`, `CF-PTX-001`, `CF-WMMA-001`, `CF-CG-001`, and `CF-LIB-001`, with `--target cdna|rdna|all`, inline `// crossfire-ignore` comments, and `[tool.crossfire]` / `crossfire.toml` config support.
- **SARIF 2.1.0 output & `--baseline` debt-gating**: `finding_fingerprint()` (normalized relative path + `rule_id` + whitespace-normalized snippet) and multiset-aware `filter_against_baseline()` so legacy CUDA repos fail CI only on newly introduced portability hazards.
- **Zero-GPU GitHub Action** (`.github/actions/audit/action.yml`): emits PR annotations, optional SARIF 2.1.0 reports, fail-closed `git diff` handling, and optional `baseline` input. Dogfooded via CI `dogfood-action`.
- **Auditor-guided multi-provider LLM porting CLI** (`crossfire audit`, `crossfire port`, `crossfire verify`, `crossfire serve`): `ProviderRegistry` supporting Anthropic Claude (with ephemeral prompt caching), Ollama, vLLM, Fireworks AI, OpenAI, Gemini (`gemini_max_tokens=8192` default), and OpenRouter; injects CDNA static audit findings into `translate_node()` and short-circuits redundant repair iterations when the ROCm sandbox is unavailable.
- **Reproducible benchmarks suite** (`benchmarks/`):
  - 48-case labeled ground-truth accuracy corpus (`33` positive, `15` negative controls; Precision `1.0000`, Recall `1.0000`, F1 `1.0000`, FPR `0.0000`).
  - 10-repo OSS CUDA sweep (`1,785` files, `520,544` LOC) + 50-finding manual precision audit (`42/50` initial -> `50/50` after `BNB_HIP`, `BUILD_HIP`, `USE_AMD_ROCM`, `__GFX9__`, and `ROCM_VERSION_MAJOR < 7` fixes).
  - Head-to-head comparison vs `rocm-check` `0.2.1` on the 48-case corpus (`33/33` vs `1/33` hazard-specific recall).
  - Zero-GPU ROCm 7.2.4 `hipcc` CI compile benchmark workflow (`.github/workflows/rocm-compile.yml`) compiling all 23 `samples/cuda/*.cu` kernels for `gfx942` and `gfx1100` (`17/23` compiled, `4/23` missing optional lib headers, `2/23` `hipcc` errors caught statically).
- **Hardened ephemeral Docker sandbox & API defaults**: `--network=none`, `--read-only`, `--cap-drop=ALL`, `--pids-limit=64`, non-root `--user 65534:65534`, finite numerical diff rejecting `bool`/`NaN`/`Inf`, fail-closed Basic Auth default, bounded rate limiter, request size limit, and user-cache default for `translation_memory.db`.

### Changed
- Packaged cleanly under the `src/crossfire` namespace with `importlib.resources` data loading for prompts and Web UI assets.
- Updated `CF-ROCM-001` messaging to cover `ROCm 7.x / 10.x+` and recognized `HIP_VERSION_MAJOR` / `HIP_VERSION` guards.
- Normalized SARIF artifact URIs for Windows paths and included `.cmake` / `.mk` files in directory walks.

### Security
- Hardened `.github/actions/audit/action.yml` (`--` end-of-flags separator, `INPUT_INSTALL_FROM` leading-dash guard, heredoc `$GITHUB_OUTPUT`), added top-level `permissions: contents: read` in CI workflows, switched `hipify_adapter.py` to private `TemporaryDirectory`, enforced symlink/containment checks in `planner.py`, restricted `git clone` protocols/hooks/submodules in `repo_cloner.py`, narrowed CORS methods/headers and disallowed `"*"`, validated `X-Forwarded-For` IPs and sanitized logs in `rate_limit.py`, and avoided leaking raw internal exceptions in `translate_task.py` and `graph.py`.
