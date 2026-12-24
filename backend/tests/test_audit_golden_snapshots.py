"""Golden snapshot tests for all 16 audit rules, dependency sync check, and AST rewrite guard."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from crossfire.analyzers.ast_guard import safe_write_cuda_rewrite, validate_cuda_rewrite
from crossfire.analyzers.wave64_auditor import _RULE_CATALOG, audit_path, audit_source

REPO_ROOT = Path(__file__).resolve().parents[2]

# Exact golden snapshot of (rel_path, rule_id, severity, line) across all 23 files in samples/cuda/
SAMPLES_CUDA_GOLDEN: list[tuple[str, str, str, int]] = [
    ("samples/cuda/06_custom_reduce.cu", "CF-W64-001", "error", 8),
    ("samples/cuda/06_custom_reduce.cu", "CF-W64-002", "error", 13),
    ("samples/cuda/08_conv2d.cu", "CF-LIB-001", "warning", 5),
    ("samples/cuda/19_textures.cu", "CF-CDNA-001", "warning", 10),
    ("samples/cuda/19_textures.cu", "CF-CDNA-001", "warning", 15),
    ("samples/cuda/19_textures.cu", "CF-LIB-001", "warning", 35),
    ("samples/cuda/19_textures.cu", "CF-CDNA-001", "warning", 51),
    ("samples/cuda/19_textures.cu", "CF-CDNA-001", "warning", 52),
    ("samples/cuda/19_textures.cu", "CF-CDNA-001", "warning", 79),
]

# Golden per-rule fixtures covering every rule in _RULE_CATALOG (exact (rule_id, severity, line))
ALL_16_RULES_GOLDEN: dict[str, tuple[str, list[tuple[str, str, int]]]] = {
    "CF-W64-001": (
        "__global__ void k() { int lane = threadIdx.x & 31; }\n",
        [("CF-W64-001", "error", 1)],
    ),
    "CF-W64-002": (
        "__global__ void k(float v) { v = __shfl_down_sync(0xFFFFFFFF, v, 1); }\n",
        [("CF-W64-002", "error", 1)],
    ),
    "CF-W64-003": (
        "__global__ void k(int p) { uint32_t m = __ballot_sync(0xFFFFFFFFFFFFFFFFULL, p); }\n",
        [("CF-W64-003", "error", 1)],
    ),
    "CF-W64-004": (
        "__global__ void k(float v) { for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xFFFFFFFFFFFFFFFFULL, v, o); }\n",
        [("CF-W64-004", "error", 1)],
    ),
    "CF-W64-005": (
        "__global__ void k(int p) { uint64_t m = __ballot_sync(0xFFFFFFFFFFFFFFFFULL, p); int c = __popc(m); }\n",
        [("CF-W64-005", "error", 1)],
    ),
    "CF-W64-006": (
        "__global__ void k(int lane) { uint64_t bit = 1u << lane; }\n",
        [("CF-W64-006", "error", 1)],
    ),
    "CF-W64-007": (
        "__global__ void k() { __syncwarp(0x0000FFFF); }\n",
        [("CF-W64-007", "warning", 1)],
    ),
    "CF-CDNA-001": (
        "__global__ void k(cudaTextureObject_t t) { float x = tex2D<float>(t, 0.0f, 0.0f); }\n",
        [("CF-CDNA-001", "warning", 1), ("CF-CDNA-001", "warning", 1)],
    ),
    "CF-ARCH-001": (
        "__global__ void k() { __pipeline_memcpy_async(nullptr, nullptr, 16); }\n",
        [("CF-ARCH-001", "error", 1)],
    ),
    "CF-FP8-001": (
        "#include <cuda_fp8.h>\n__global__ void k(__nv_fp8_e4m3* p) {}\n",
        [("CF-FP8-001", "warning", 1), ("CF-FP8-001", "warning", 2)],
    ),
    "CF-ROCM-001": (
        "__global__ void k() { int w = __AMDGCN_WAVEFRONT_SIZE; }\n",
        [("CF-ROCM-001", "warning", 1)],
    ),
    "CF-ATTR-001": (
        "__global__ void __launch_bounds__(256, 2) k() {}\n",
        [("CF-ATTR-001", "warning", 1)],
    ),
    "CF-PTX-001": (
        '__global__ void k() { asm volatile("bar.sync 0;"); }\n',
        [("CF-PTX-001", "error", 1)],
    ),
    "CF-WMMA-001": (
        "#include <mma.h>\nusing namespace nvcuda::wmma;\n",
        [("CF-WMMA-001", "error", 1), ("CF-WMMA-001", "error", 2)],
    ),
    "CF-CG-001": (
        "#include <cooperative_groups.h>\n__global__ void k() { auto g = cg::tiled_partition<32>(cg::this_thread_block()); }\n",
        [("CF-CG-001", "warning", 2)],
    ),
    "CF-LIB-001": (
        "#include <cudnn.h>\n",
        [("CF-LIB-001", "warning", 1)],
    ),
}


class TestAuditGoldenSnapshots:
    def test_samples_cuda_exact_golden_snapshot(self):
        samples_dir = REPO_ROOT / "samples" / "cuda"
        assert len(list(samples_dir.glob("*.cu"))) == 23

        findings = audit_path(samples_dir)
        actual = [
            (
                Path(f.file).relative_to(REPO_ROOT).as_posix()
                if Path(f.file).is_absolute()
                else Path(f.file).as_posix(),
                f.rule_id,
                f.severity,
                f.line,
            )
            for f in findings
        ]
        assert actual == SAMPLES_CUDA_GOLDEN

    def test_every_catalog_rule_has_golden_snapshot(self):
        assert set(ALL_16_RULES_GOLDEN.keys()) == set(_RULE_CATALOG.keys())

    @pytest.mark.parametrize("rule_id", sorted(ALL_16_RULES_GOLDEN.keys()))
    def test_golden_rule_snapshot(self, rule_id: str):
        source, expected = ALL_16_RULES_GOLDEN[rule_id]
        findings = audit_source(source, filename=f"golden_{rule_id}.cu")
        actual = [(f.rule_id, f.severity, f.line) for f in findings]
        assert actual == expected


class TestDepsSyncCheck:
    @staticmethod
    def _load_sync_module():
        spec = importlib.util.spec_from_file_location(
            "check_deps_sync", REPO_ROOT / "scripts" / "check_deps_sync.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_repo_requirements_and_dockerfile_in_sync(self):
        mod = self._load_sync_module()
        assert mod.check_repo_sync(REPO_ROOT) == []

    def test_detects_missing_dep_and_dockerfile_comment_drift(self, tmp_path: Path):
        mod = self._load_sync_module()
        (tmp_path / "pyproject.toml").write_text(
            '[project]\ndependencies = ["pydantic>=2.0", "langchain-core>=0.3.0"]\n',
            encoding="utf-8",
        )
        (tmp_path / "requirements.txt").write_text("pydantic>=2.0\n", encoding="utf-8")
        (tmp_path / "Dockerfile").write_text(
            "# Base: ROCm 7.2.3 + PyTorch 2.6\nFROM rocm/pytorch:rocm7.2.3_ubuntu24.04_py3.11_pytorch_3.0\n",
            encoding="utf-8",
        )
        errors = mod.check_repo_sync(tmp_path)
        assert len(errors) == 2
        assert any("langchain-core" in e for e in errors)
        assert any("PyTorch 2.6" in e for e in errors)


class TestAstRewriteGuard:
    def test_valid_rewrite_passes_and_produces_diff(self):
        original = "void k(float v) { v = __shfl_down_sync(0xFFFFFFFF, v, 1); }\n"
        rewritten = "void k(float v) { v = __shfl_down_sync(0xFFFFFFFFFFFFFFFFULL, v, 1); }\n"
        res = validate_cuda_rewrite(original, rewritten, filename="k.cu")
        assert res.ok is True
        assert res.original_errors == 0
        assert res.rewritten_errors == 0
        assert res.new_errors == 0
        assert "0xFFFFFFFFFFFFFFFFULL" in res.diff

        cuda_orig = "__global__ void k(float v) { v = __shfl_down_sync(0xFFFFFFFF, v, 1); }\n"
        cuda_new = "__global__ void k(float v) { v = __shfl_down_sync(0xFFFFFFFFFFFFFFFFULL, v, 1); }\n"
        cuda_res = validate_cuda_rewrite(cuda_orig, cuda_new, filename="k.cu")
        assert cuda_res.ok is True
        assert cuda_res.new_errors == 0
        assert cuda_res.rewritten_errors == cuda_res.original_errors

    def test_syntax_breaking_rewrite_is_rejected_without_touching_disk(self, tmp_path: Path):
        target = tmp_path / "kernel.cu"
        original = "__global__ void k() { int lane = threadIdx.x & 31; }\n"
        broken = "__global__ void k() { int lane = threadIdx.x & ;;; ( }\n"
        target.write_text(original, encoding="utf-8")

        res = safe_write_cuda_rewrite(target, broken, dry_run=False)
        assert res.ok is False
        assert res.written is False
        assert res.new_errors > 0
        assert len(res.error_spans) > 0
        assert target.read_text(encoding="utf-8") == original

    def test_dry_run_validates_without_modifying_disk(self, tmp_path: Path):
        target = tmp_path / "kernel.cu"
        original = "__global__ void k() { int lane = threadIdx.x & 31; }\n"
        rewritten = "__global__ void k() { int lane = threadIdx.x & (warpSize - 1); }\n"
        target.write_text(original, encoding="utf-8")

        dry = safe_write_cuda_rewrite(target, rewritten, dry_run=True)
        assert dry.ok is True
        assert dry.dry_run is True
        assert dry.written is False
        assert "warpSize - 1" in dry.diff
        assert target.read_text(encoding="utf-8") == original

        applied = safe_write_cuda_rewrite(target, rewritten, dry_run=False)
        assert applied.ok is True
        assert applied.written is True
        assert target.read_text(encoding="utf-8") == rewritten
