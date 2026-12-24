# Crossfire v1.0.0

**PyPI:** https://pypi.org/project/crossfire-rocm/
**Repository:** https://github.com/VampFay/crossfire-cuda-to-rocm

Crossfire v1.0.0 is now live on PyPI. It ships a zero-GPU, zero-API-key CUDA-to-ROCm Wave64 static auditor, GitHub Action, pre-commit hook, SARIF 2.1.0 & JSON Schema exports, and a multi-provider LLM repair agent.

## Install

```bash
pip install crossfire-rocm
crossfire audit ./src --target cdna --format terminal
```

## Highlights

- **16 Deterministic Wave64 & ROCm Rules:** Catches hardcoded `WARP_SIZE = 32`, `0xFFFFFFFF` 32-bit lane masks, `uint32_t` ballot truncation, `offset = 16` warp reductions, 32-bit bit-intrinsics on ballot masks, `1 << lane` UB shifts, CDNA unsupported textures (`CF-CDNA-001`), Hopper `cp.async`/TMA (`CF-ARCH-001`), FP8 `e4m3`/`e5m2` vs `FNUZ` mismatches (`CF-FP8-001`), inline PTX, Tensor Core WMMA, and deprecated ROCm 7.x macros.
- **Verified Benchmarks:** `1.0000` Precision / Recall / F1 (`0.0000` FPR) on the 48-case ground-truth corpus, `50/50` (`100%`) manual precision across 5 OSS repos, and **1,153 CDNA hazards flagged in 31.74s** across `vllm`, `llama.cpp`, `faiss`, `cutlass`, and `flash-attention` (see [benchmarks/BENCHMARKS.md](../benchmarks/BENCHMARKS.md)).
- **CI & Developer Workflows:**
  - GitHub Action (`uses: VampFay/crossfire-cuda-to-rocm@v1.0.0`) with SARIF 2.1.0 Code Scanning uploads, `--baseline` debt-gating, and optional PR summary comments (`comment-pr: true`).
  - Pre-commit hook (`crossfire-audit`) via `.pre-commit-hooks.yaml`.
  - Structured exit codes (`0` clean, `1` findings threshold hit, `2` usage/config error, `3` sandbox unavailable) and `crossfire schema` JSON Schema export.
  - Typed package (`py.typed`) supporting Python 3.11, 3.12, and 3.13.
