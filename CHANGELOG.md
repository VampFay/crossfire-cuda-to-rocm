# Changelog

All notable changes to `crossfire-rocm` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
