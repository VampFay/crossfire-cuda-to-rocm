# Crossfire

[![CI](https://github.com/VampFay/crossfire-cuda-to-rocm/actions/workflows/ci.yml/badge.svg)](https://github.com/VampFay/crossfire-cuda-to-rocm/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/crossfire-rocm.svg)](https://pypi.org/project/crossfire-rocm/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/VampFay/crossfire-cuda-to-rocm/blob/main/LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![ROCm 7.2+](https://img.shields.io/badge/ROCm-7.2+-red.svg)](https://rocm.docs.amd.com/)

![Crossfire](https://raw.githubusercontent.com/VampFay/crossfire-cuda-to-rocm/main/assets/cover_image.png)

Crossfire is a CUDA-to-ROCm portability toolkit combining a **zero-GPU Wave64 static auditor** (ready for CI use, with SARIF 2.1.0 output and a GitHub Action), a **provider-agnostic LLM repair agent** (Beta, pending live MI300X ROCm CI validation; Anthropic Claude, Ollama, vLLM, Fireworks, OpenAI, Gemini, OpenRouter), and an **ephemeral Docker ROCm compile-run-diff sandbox** (Beta, pending live ROCm hardware CI).

> **Proof of Value (Zero GPU):** Across 5 flagship public CUDA repositories (`vllm`, `llama.cpp`, `faiss`, `cutlass`, `flash-attention` — 1,405 files, 445,555 LOC), `crossfire audit --target cdna` flags **1,080 static findings in 20.10s** (unverified automated rule hits; see precision notes below). See the [one-command proof-of-value table](benchmarks/BENCHMARKS.md#0-one-command-proof-of-value-5-flagship-cuda-repos).

## Maturity & Component Status

| Component | Status | Notes |
|---|---|---|
| **Wave64 Static Auditor & `crossfire audit` CLI / GitHub Action** | **Porting Scanner & Triage** | Zero GPU, zero API keys, deterministic AST + regex rules, SARIF 2.1.0, optional `--compile-commands` build-aware mode |
| **Multi-Provider LLM Agent (`crossfire port`)** | **Beta** | End-to-end mocked/stubbed test suite passes; live ROCm hardware CI pending |
| **Ephemeral Docker ROCm Sandbox (`crossfire verify` / API)** | **Beta** | Hardened `docker run --rm` invocation tested; requires live AMD ROCm 7.2 host for execution |

---

## Benchmarks & Static Precision

See the full reproducible report in [benchmarks/BENCHMARKS.md](https://github.com/VampFay/crossfire-cuda-to-rocm/blob/main/benchmarks/BENCHMARKS.md).

| Benchmark Suite | Scope | Verified Result |
|---|---|---|
| **Labeled Ground-Truth Accuracy Corpus** (`run_accuracy_benchmark.py`) | 48 self-contained CUDA/C++ cases (33 positive, 15 negative controls) across all 16 rules (`cdna` & `rdna`) | **Precision `1.0000`**, **Recall `1.0000`**, **F1 `1.0000`**, **FPR `0.0000`** (`34 TP`, `0 FP`, `0 FN`, `734 TN`) |
| **Out-of-Sample 100-Error Manual Precision Audit (`v1.0.1` baseline)** (`TensorRT-LLM`, `DeepSpeed`, `TransformerEngine`, `FBGEMM`, `instant-ngp`) | 100 deterministically sampled `severity=error` findings (`seed=20261224`, `--target cdna`) across 5 untouched CUDA repos | **72/100 (`72.0%`, 95% CI `[62.5%, 79.9%]`)** strict HIP-live precision / **72/80 (`90.0%`, 95% CI `[81.5%, 94.8%]`)** on non-vendored kernel code (excl. 20 vendored `cuda_ptx.h` `__libcuda_ptx_isa` guards; fresh post-`v1.0.2` re-audit pending) |
| **Head-to-Head vs `rocm-check` `0.2.1`** (`run_competitor_benchmark.py`) | Same 48-case kernel/build corpus (33 pos, 15 neg) | Hazard-specific recall: **Crossfire `33/33` (`100%`, `0/15` FPR)** vs **`rocm-check` `1/33` (`3.0%`)** (`14/15` `any_finding` FPR) |
| **10-Repo OSS CUDA Sweep** (`run_oss_benchmark.py`) | `llama.cpp`, `flash-attention`, `bitsandbytes`, `faiss`, `vllm`, `xformers`, `pytorch/vision`, `cutlass`, `cupy`, `whisper.cpp` (**1,792 files**, **522,021 LOC**) | **1,159 findings** (`--target cdna`, `24.24s`) / **594 findings** (`--target rdna`, `24.90s`) |
| **ROCm `hipcc` CI Compilation** ([`hipcc_compile_results.json`](https://github.com/VampFay/crossfire-cuda-to-rocm/blob/main/benchmarks/hipcc_compile_results.json)) | 23 samples in `samples/cuda/` compiled with ROCm 7.2.4 `hipcc` (`gfx942` & `gfx1100`) | **17/23 compiled** on both `gfx942` & `gfx1100` (`4/23` missing optional lib, `2/23` `hipcc` errors — **2/2 `gfx942` errors caught statically**) |
| **ROCm Hardware Execution** (`run_hardware_validation.py`) | 23 samples in `samples/cuda/` (`hipcc` + `rocminfo` + `crossfire verify`) | Pending live MI300X (`gfx942`) / RX 7900 XTX (`gfx1100`) run |

### How Crossfire Compares

| Tool | Primary Focus | Zero-GPU Static Audit | Wave64 / CDNA Kernel Rules | SARIF / Debt-Gating | Active Porting / Repair | Runtime Model |
|---|---|---|---|---|---|---|
| **Crossfire** | CUDA-to-ROCm kernel portability | Yes (`pip install crossfire-rocm`) | **16 rules** (`CF-W64-*`, `CF-CDNA-001`, `CF-FP8-001`, `CF-ARCH-001`) | Yes (SARIF 2.1.0 + `--baseline`) | HIPIFY + auditor-guided multi-provider LLM repair | Native HIP (source-level) |
| **HIPIFY** | Mechanical API translation | No (translation tool) | No Wave64 / CDNA static audit | No | Deterministic API mapping | Native HIP (source-level) |
| **`rocm-check`** | Repo-level readiness (Python/Docker/config) | Yes | Limited (no Wave64/CDNA/PTX/FP8 kernel rules) | No | Audit only | N/A |
| **AMD MOAT (`amd/skills`)** | Agent skills / guided porting workflows | Prompt/skill driven | Guidance-based (not standalone SARIF CLI) | No | LLM agent workflows | Native HIP |
| **ZLUDA** | Binary CUDA translation layer | No (runtime) | N/A (drop-in runtime) | No | No source migration | Runtime translation |
| **SCALE** | Alternative CUDA-compatible compiler | No (compiler toolchain) | N/A (compiles CUDA directly) | No | No HIP source output | Custom compiler |

---

## 10-Second Quick Start (Zero GPU / Zero API Keys)

Audit any CUDA codebase on a laptop or CI runner for Wave64 traps, inline PTX, Tensor Core intrinsics, and library portability gaps:

```bash
# Core CLI + Wave64 static auditor (zero GPU / lightweight)
pip install crossfire-rocm
crossfire audit ./src --format terminal

# Optional extras:
pip install "crossfire-rocm[server]"   # FastAPI backend, Web UI, Redis/RQ worker
pip install "crossfire-rocm[rag]"      # ChromaDB + sentence-transformers RAG retriever
```

Emit SARIF 2.1.0 for GitHub Code Scanning, target AMD CDNA (`--target cdna`) or RDNA Wave32 (`--target rdna`, skipping Wave64-only `CF-W64-001`..`006`), or suppress rules via `// crossfire-ignore` / `[tool.crossfire]`:

```bash
crossfire audit samples/cuda/ --target cdna --format terminal
crossfire audit samples/cuda/ --target rdna --format terminal
crossfire audit samples/cuda/ --format sarif --output crossfire.sarif
crossfire audit samples/cuda/ --ignore CF-LIB-001 --format json --fail-on error

# Legacy CUDA repo debt-gating (fail CI only on newly introduced hazards)
crossfire audit ./src --format json --output crossfire-baseline.json --fail-on none
crossfire audit ./src --baseline crossfire-baseline.json --fail-on error
```

---

## Wave64 & CUDA Portability Audit Rules

| Rule ID | Severity | What It Catches |
|---|---|---|
| `CF-W64-001` | `error` (`cdna`/`all`, skipped on `rdna`) | Hardcoded warp size `32` (`#define WARP_SIZE 32`, `tid & 31`, `tid % 32`, `tid >> 5`, `shared[tid / 32]` on GPU warp/thread vars) |
| `CF-W64-002` | `error` (`cdna`/`all`, skipped on `rdna`) | 32-bit active mask (`0xFFFFFFFF`, `~0u`, `UINT_MAX`) in `__shfl_*_sync`, `__ballot_sync`, `__any_sync`, `__all_sync`, `__activemask` |
| `CF-W64-003` | `error` (`cdna`/`all`, skipped on `rdna`) | 32-bit `uint32_t` / `unsigned int` storing `__ballot`, `__ballot_sync`, or `__activemask` (truncates lanes 32–63 on Wave64) |
| `CF-W64-004` | `error` (`cdna`/`all`, skipped on `rdna`) | Warp-shuffle reduction loop starting at `offset = 16` instead of `warpSize / 2` |
| `CF-W64-005` | `error` (`cdna`/`all`, skipped on `rdna`) | 32-bit bit-intrinsics (`__popc`, `__ffs`, `__clz`, `__brev`) applied to `__ballot` / `__ballot_sync` / `__activemask` (use `*ll` variants) |
| `CF-W64-006` | `error` (`cdna`/`all`, skipped on `rdna`) | 32-bit lane bit-shift (`1 << lane`, `1u << lane_id`) invoking UB when `lane >= 32` on Wave64 (use `1ULL << lane`) |
| `CF-W64-007` | `warning` | Partial/non-full `__syncwarp(mask)` mask argument with non-trivial divergence semantics on AMD SIMT |
| `CF-CDNA-001` | `error` (`cdna`) / `warning` (`all`) | Hardware texture/image calls (`tex1D`, `tex2D`, `cudaTextureObject_t`, `surf2D*`) unsupported on CDNA (`__HIP_NO_IMAGE_SUPPORT == 1`) |
| `CF-ARCH-001` | `error` | NVIDIA-only async copy / Hopper TMA primitives (`__pipeline_memcpy_async`, `cuda::memcpy_async`, `cp.async`, `CUtensorMap`) |
| `CF-FP8-001` | `warning` | `<cuda_fp8.h>` / `__nv_fp8_e4m3` / `__nv_fp8_e5m2` (OCP E4M3FN vs MI300X E4M3FNUZ NaN/bias incompatibility) |
| `CF-ROCM-001` | `warning` | Deprecated `__AMDGCN_WAVEFRONT_SIZE` / `__AMDGCN_WAVEFRONT_SIZE__` macro in ROCm 7.x / 10.x+ (use `warpSize`) |
| `CF-ATTR-001` | `warning` | `__launch_bounds__(maxThreads, minBlocks)` second-argument semantic difference on HIP |
| `CF-PTX-001` | `error` | Inline assembly (`asm` / `asm volatile` / `__asm__`) not portable to AMD GPUs |
| `CF-WMMA-001` | `error` | NVIDIA Tensor Core `nvcuda::wmma` / `mma.h` / `mma.sync` requiring `rocWMMA` or MFMA |
| `CF-CG-001` | `warning` | Sub-warp `cooperative_groups::tiled_partition<32>` or `<16>` assumptions |
| `CF-LIB-001` | `warning` / `info` | `cuDNN` (`MIOpen`), `cublasLt`/TF32, `cuFFT`, `cuRAND`, `NCCL`, `cudaResourceDesc` (`hipResourceDesc`), and unsupported `nvcc` flags |

---

## GitHub Action (Zero GPU)

Add automated PR annotations and SARIF uploads to any CUDA repository using [action.yml](https://github.com/VampFay/crossfire-cuda-to-rocm/blob/main/action.yml) (use `fetch-depth: 0` when auto-detecting changed files so `git diff` does not fail on shallow clones, and pin a release tag or commit SHA rather than `@main`):

```yaml
name: CUDA Portability Audit
on: [pull_request]

jobs:
  crossfire-audit:
    runs-on: ubuntu-latest
    permissions:
      security-events: write
      contents: read
    steps:
      - uses: actions/checkout@v4
        with:
          fetch-depth: 0
      # Pin a release tag (e.g. @v1.0.2) or full commit SHA in production workflows
      - uses: VampFay/crossfire-cuda-to-rocm@v1.0.2
        with:
          path: "src/"
          target: "cdna"
          fail-on: "error"
          sarif-file: "crossfire.sarif"
          # baseline: "crossfire-baseline.json"  # optional: gate only newly introduced hazards
      - uses: github/codeql-action/upload-sarif@v3
        if: always()
        with:
          sarif_file: crossfire.sarif
```

### Pre-Commit Hook

Catch Wave64 traps locally before pushing by adding Crossfire to `.pre-commit-config.yaml`:

```yaml
repos:
  - repo: https://github.com/VampFay/crossfire-cuda-to-rocm
    rev: v1.0.2
    hooks:
      - id: crossfire-audit
        args: ["--target", "cdna", "--fail-on", "error"]
```

### Add the Crossfire Badge to Your README

```markdown
[![Wave64 Audited by Crossfire](https://img.shields.io/badge/Wave64%20Audited-Crossfire-red?logo=amd)](https://github.com/VampFay/crossfire-cuda-to-rocm)
```

---

## Provider-Agnostic Translation & Multi-File Migration

Crossfire pairs deterministic `hipify-clang` / `hipify-perl` passes with an iterative repair loop (`translate -> compile -> run -> numerical diff -> debug`) backed by `ProviderRegistry`:

| Provider | Environment Variables | Notes |
|---|---|---|
| **Anthropic Claude** | `CROSSFIRE_PROVIDER=anthropic`, `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL=claude-sonnet-4-6` | Uses `cache_control: {"type": "ephemeral"}` prompt caching for system + RAG context |
| **Ollama (Local)** | `CROSSFIRE_PROVIDER=ollama`, `OLLAMA_BASE_URL=http://localhost:11434/v1`, `OLLAMA_MODEL=qwen2.5-coder:14b` | Local OpenAI-compatible inference |
| **vLLM (Local ROCm)** | `CROSSFIRE_PROVIDER=vllm`, `VLLM_URL=http://localhost:8001`, `VLLM_MODEL=unsloth/gemma-4-12b-it` | Merges system prompt into user message for Gemma models |
| **Fireworks AI** | `CROSSFIRE_PROVIDER=fireworks`, `FIREWORKS_API_KEY`, `FIREWORKS_MODEL` | Remote OpenAI-compatible endpoint |
| **OpenAI / Gemini / OpenRouter** | `CROSSFIRE_PROVIDER=openai\|gemini\|openrouter` + provider API key | Configurable via `config.py` |
| **Automatic Escalation** | `CROSSFIRE_ESCALATION_PROVIDER=anthropic` | Escalates automatically if local repair oscillates or fails |

```bash
# Port a single CUDA file (without Docker/GPU sandbox)
crossfire port samples/cuda/01_vector_add.cu --no-sandbox --provider anthropic --output vec_add.hip

# Port a multi-file CUDA directory (resolves local .cuh DAG + generates CMake/setup.py patches)
crossfire port ./my_cuda_repo --no-sandbox --output ./ported_hip

# Compile, run, and verify a .hip file inside the ROCm sandbox
crossfire verify vec_add.hip --baseline samples/baselines/01_vector_add_outputs.json --arch gfx942

# Launch the FastAPI backend + Web UI (http://127.0.0.1:8000/ui/)
crossfire serve --host 127.0.0.1 --port 8000
```

---

## Architecture & Security Boundaries

```mermaid
flowchart LR
    A[CUDA Source / Repo] --> B[Wave64 Auditor & CudaAnalyzer]
    B --> C["HIPIFY + LLM Repair (ProviderRegistry)"]
    C --> D["Ephemeral Docker Sandbox (hipcc)"]
    D -->|pass| E[Isolated Run]
    D -->|fail| G[Diagnostics + Oscillation Check]
    E --> F[Finite Numerical Diff]
    F -->|pass| H[Verified Result]
    F -->|fail| G
    G --> C
```

- **Ephemeral container sandbox:** `SandboxClient.compile()` and `run()` invoke `docker run --rm` with `--network=none`, `--read-only`, `--cap-drop=ALL`, `--security-opt=no-new-privileges:true`, `--pids-limit=64`, `--user 65534:65534`, validate `include_dirs` strictly within permitted sandbox/temp roots, and mount only the single job's temporary directory (`/work`) plus validated read-only `-I` headers. Direct host execution (`compile_direct`/`run_direct`) is disabled unless `ALLOW_UNSAFE_LOCAL_EXEC=true` is explicitly set. Container isolation still shares the Linux host kernel and GPU driver stack (`/dev/kfd`, `/dev/dri`)—see [SECURITY.md](https://github.com/VampFay/crossfire-cuda-to-rocm/blob/main/SECURITY.md).
- **Honest verification levels:** Results carry `VerificationLevel` (`analyzed`, `translated`, `compiled`, `executed`, `test_verified`, `differentially_verified`, `benchmarked`, `blocked`) derived strictly from observed evidence. Stub mode never fabricates `success=True`.
- **Finite numerical diff:** `SandboxClient.diff()` rejects `bool`, `NaN`, `Inf`, and `-Inf` values as immediate mismatches.

---

## Project Structure

```
src/crossfire/
├── cli.py        # crossfire CLI (audit, port, verify, serve)
├── agents/       # LangGraph state machine, budget guards, oscillation escalation
├── analyzers/    # Tree-sitter CUDA analyzer + Wave64 AST/SARIF auditor
├── models/       # ProviderRegistry, AnthropicClient, OpenAICompatClient, vLLM, Fireworks
├── sandbox/      # Ephemeral Docker ROCm compiler/runner, diff, rocprofv3 profiler
├── migration/    # hipify adapter, multi-file .cuh DAG planner, CMake/setup.py patcher
├── memory/       # SQLite translation cache
├── rag/          # ChromaDB ROCm documentation retriever
├── middleware/   # Basic Auth (fail-closed default), bounded Rate Limiter, 1 MiB Size Limit
├── routers/      # FastAPI REST & SSE endpoints
├── ws/           # Authenticated WebSocket status stream + Redis Pub/Sub bridge
└── ui/           # Web UI (/ui/)

samples/cuda/         # 23 CUDA programs (including Wave64 non-pow2 & 64-bit ballot cases)
samples/baselines/    # Analytical baseline fixtures
action.yml            # Zero-GPU composite GitHub Action (Marketplace root)
```

---

## Development & Testing

```bash
pip install -e ".[dev]"
ruff check .
FIREWORKS_API_KEY=test ALLOW_STUB_FALLBACK=true ALLOW_STUB_SANDBOX=true pytest backend/tests/ -v
```

---

## Limitations

- **Analytical baselines:** Sample baselines are analytically computed rather than captured from live NVIDIA hardware unless live differential verification artifacts are supplied.
- **cuDNN and Triton:** Best-effort semantic translation; manual review is recommended for complex fused kernels.
- **Build systems:** `build_migrator.py` generates `git apply`-ready patch suggestions for `CMakeLists.txt` and `setup.py` rather than executing full multi-target CMake builds automatically.

---

## Security & Community

- Security model and vulnerability reporting: [SECURITY.md](https://github.com/VampFay/crossfire-cuda-to-rocm/blob/main/SECURITY.md)
- Contributing guide: [CONTRIBUTING.md](https://github.com/VampFay/crossfire-cuda-to-rocm/blob/main/CONTRIBUTING.md)
- Code of conduct: [CODE_OF_CONDUCT.md](https://github.com/VampFay/crossfire-cuda-to-rocm/blob/main/CODE_OF_CONDUCT.md)
- License: [MIT](https://github.com/VampFay/crossfire-cuda-to-rocm/blob/main/LICENSE)
