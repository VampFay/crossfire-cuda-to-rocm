"""Labeled ground-truth accuracy benchmark for the Crossfire Wave64 static auditor.

Evaluates per-rule True Positives (TP), False Positives (FP), False Negatives (FN),
True Negatives (TN), Precision, Recall, F1, and False Positive Rate (FPR) across all
16 Crossfire rules on positive bug snippets and adversarial negative controls.

Usage:
    python benchmarks/run_accuracy_benchmark.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from crossfire.analyzers.wave64_auditor import _RULE_CATALOG, audit_source


@dataclass(frozen=True)
class BenchmarkCase:
    """Single labeled ground-truth snippet in the accuracy corpus."""

    case_id: str
    category: str
    filename: str
    target: str
    expected_rules: tuple[str, ...]
    source: str
    notes: str = ""


CORPUS: tuple[BenchmarkCase, ...] = (
    # ---- CF-W64-001: Hardcoded warp size 32 ----
    BenchmarkCase(
        case_id="w64_001_define_macro_cdna",
        category="positive",
        filename="reduce.cu",
        target="cdna",
        expected_rules=("CF-W64-001",),
        source="#define WARP_SIZE 32\n__global__ void k(float* x) { x[threadIdx.x] = 1.0f; }\n",
    ),
    BenchmarkCase(
        case_id="w64_001_lane_bitmask_mod_shift",
        category="positive",
        filename="warp_math.cu",
        target="cdna",
        expected_rules=("CF-W64-001",),
        source=(
            "__global__ void k(int* out) {\n"
            "    int tid = threadIdx.x;\n"
            "    int lane = tid & 31;\n"
            "    int wid = tid >> 5;\n"
            "    int mod_lane = tid % 32;\n"
            "    out[tid] = lane + wid + mod_lane;\n"
            "}\n"
        ),
    ),
    BenchmarkCase(
        case_id="w64_001_shared_warp_buffer_and_div32",
        category="positive",
        filename="shared_warp.cu",
        target="cdna",
        expected_rules=("CF-W64-001",),
        source=(
            "__global__ void reduce_blk(float* out, const float* in) {\n"
            "    __shared__ float warp_sums[32];\n"
            "    int tid = threadIdx.x;\n"
            "    warp_sums[tid / 32] = in[tid];\n"
            "    out[0] = warp_sums[0];\n"
            "}\n"
        ),
    ),
    # ---- CF-W64-002: 32-bit active mask in warp primitives ----
    BenchmarkCase(
        case_id="w64_002_shfl_down_0xffffffff",
        category="positive",
        filename="shfl.cu",
        target="cdna",
        expected_rules=("CF-W64-002",),
        source=(
            "__device__ float shfl_step(float v) {\n"
            "    return __shfl_down_sync(0xFFFFFFFF, v, 1);\n"
            "}\n"
        ),
    ),
    BenchmarkCase(
        case_id="w64_002_tilde_0u_and_uint_max",
        category="positive",
        filename="masks.cu",
        target="cdna",
        expected_rules=("CF-W64-002",),
        source=(
            "__device__ int vote_ops(int p, int v) {\n"
            "    int a = __any_sync(~0u, p);\n"
            "    int b = __all_sync(UINT_MAX, p);\n"
            "    int c = __shfl_xor_sync(0xFFFFFFFFu, v, 1);\n"
            "    return a + b + c;\n"
            "}\n"
        ),
    ),
    # ---- CF-W64-003: 32-bit storage of 64-bit ballot/activemask ----
    BenchmarkCase(
        case_id="w64_003_uint32_ballot_sync",
        category="positive",
        filename="ballot32.cu",
        target="cdna",
        expected_rules=("CF-W64-003",),
        source=(
            "__device__ uint32_t mask_sync(int pred) {\n"
            "    uint32_t m = __ballot_sync(0xFFFFFFFFFFFFFFFFULL, pred);\n"
            "    return m;\n"
            "}\n"
        ),
    ),
    BenchmarkCase(
        case_id="w64_003_unsigned_unmasked_ballot_and_activemask",
        category="positive",
        filename="ballot_unmasked.cu",
        target="cdna",
        expected_rules=("CF-W64-003",),
        source=(
            "__device__ unsigned mask_unmasked(int pred) {\n"
            "    uint32_t a = __ballot(pred);\n"
            "    unsigned b = __activemask();\n"
            "    return a | b;\n"
            "}\n"
        ),
    ),
    # ---- CF-W64-004: Warp-shuffle reduction starting at offset = 16 ----
    BenchmarkCase(
        case_id="w64_004_for_offset_16_halving",
        category="positive",
        filename="reduce16.cu",
        target="cdna",
        expected_rules=("CF-W64-004",),
        source=(
            "__device__ float warp_reduce(float val) {\n"
            "    for (int offset = 16; offset > 0; offset >>= 1) {\n"
            "        val += __shfl_down_sync(0xFFFFFFFFFFFFFFFFULL, val, offset);\n"
            "    }\n"
            "    return val;\n"
            "}\n"
        ),
    ),
    BenchmarkCase(
        case_id="w64_004_unrolled_shfl_xor_16",
        category="positive",
        filename="unrolled16.cu",
        target="cdna",
        expected_rules=("CF-W64-004",),
        source=(
            "__device__ float reduce_unrolled(float val) {\n"
            "    val += __shfl_xor(val, 16);\n"
            "    val += __shfl_xor(val, 8);\n"
            "    val += __shfl_xor(val, 4);\n"
            "    val += __shfl_xor(val, 2);\n"
            "    val += __shfl_xor(val, 1);\n"
            "    return val;\n"
            "}\n"
        ),
    ),
    # ---- CF-W64-005: 32-bit bit intrinsics on ballot/activemask ----
    BenchmarkCase(
        case_id="w64_005_popc_on_unmasked_ballot",
        category="positive",
        filename="popc_ballot.cu",
        target="cdna",
        expected_rules=("CF-W64-005",),
        source="__device__ int count_pred(int p) {\n    return __popc(__ballot(p));\n}\n",
    ),
    BenchmarkCase(
        case_id="w64_005_ffs_clz_brev_on_ballot_var",
        category="positive",
        filename="ffs_ballot.cu",
        target="cdna",
        expected_rules=("CF-W64-005",),
        source=(
            "__device__ int first_lane(int p) {\n"
            "    uint64_t m = __ballot_sync(0xFFFFFFFFFFFFFFFFULL, p);\n"
            "    return __ffs(m) + __clz(m) + (int)__brev(m);\n"
            "}\n"
        ),
    ),
    # ---- CF-W64-006: 32-bit lane bit-shift ----
    BenchmarkCase(
        case_id="w64_006_1u_shl_lane",
        category="positive",
        filename="lane_shift.cu",
        target="cdna",
        expected_rules=("CF-W64-006",),
        source=(
            "__global__ void lane_bit(uint64_t* out) {\n"
            "    unsigned lane_id = threadIdx.x;\n"
            "    out[0] = (1u << lane_id);\n"
            "}\n"
        ),
    ),
    BenchmarkCase(
        case_id="w64_006_explicit_uint32_cast_shift",
        category="positive",
        filename="lane_shift_cast.cu",
        target="cdna",
        expected_rules=("CF-W64-006",),
        source=(
            "__device__ uint32_t bit_for(int lane) {\n"
            "    return ((uint32_t)1 << lane);\n"
            "}\n"
        ),
    ),
    # ---- CF-W64-007: Partial __syncwarp(mask) ----
    BenchmarkCase(
        case_id="w64_007_partial_syncwarp_cdna",
        category="positive",
        filename="syncwarp.cu",
        target="cdna",
        expected_rules=("CF-W64-007",),
        source="__device__ void half_sync(unsigned mask) {\n    __syncwarp(0x0000FFFF);\n    __syncwarp(mask);\n}\n",
    ),
    BenchmarkCase(
        case_id="w64_007_partial_syncwarp_rdna",
        category="positive",
        filename="syncwarp_rdna.cu",
        target="rdna",
        expected_rules=("CF-W64-007",),
        source="__device__ void half_sync() {\n    __syncwarp(0x0F0F0F0F);\n}\n",
    ),
    # ---- CF-CDNA-001: Hardware texture/image calls on CDNA ----
    BenchmarkCase(
        case_id="cdna_001_tex2d_cdna",
        category="positive",
        filename="tex2d.cu",
        target="cdna",
        expected_rules=("CF-CDNA-001",),
        source=(
            "__global__ void sample_tex(cudaTextureObject_t tex, float* out) {\n"
            "    out[0] = tex2D<float>(tex, 0.5f, 0.5f);\n"
            "}\n"
        ),
    ),
    BenchmarkCase(
        case_id="cdna_001_surf2d_and_tex1dfetch_cdna",
        category="positive",
        filename="surf2d.cu",
        target="cdna",
        expected_rules=("CF-CDNA-001",),
        source=(
            "__global__ void rw_surf(cudaSurfaceObject_t s, cudaTextureObject_t t, float* out) {\n"
            "    float v = tex1Dfetch<float>(t, 0);\n"
            "    surf2Dwrite(v, s, 0, 0);\n"
            "    out[0] = v;\n"
            "}\n"
        ),
    ),
    # ---- CF-ARCH-001: NVIDIA-only async copy / TMA / Hopper ----
    BenchmarkCase(
        case_id="arch_001_memcpy_async_and_tensor_map",
        category="positive",
        filename="hopper_tma.cu",
        target="cdna",
        expected_rules=("CF-ARCH-001",),
        source=(
            "#include <cuda/pipeline>\n"
            "__global__ void stage(void* dst, const void* src, CUtensorMap tmap) {\n"
            "    __pipeline_memcpy_async(dst, src, 16);\n"
            "    cuda::memcpy_async(dst, src, 16);\n"
            "    (void)tmap;\n"
            "}\n"
        ),
    ),
    BenchmarkCase(
        case_id="arch_001_cutensor_encode_host",
        category="positive",
        filename="tma_host.cu",
        target="rdna",
        expected_rules=("CF-ARCH-001",),
        source="void init_tma() {\n    cuTensorMapEncodeTiled();\n}\n",
    ),
    # ---- CF-FP8-001: CUDA FP8 header / types ----
    BenchmarkCase(
        case_id="fp8_001_cuda_fp8_header_and_types",
        category="positive",
        filename="fp8.cu",
        target="cdna",
        expected_rules=("CF-FP8-001",),
        source=(
            "#include <cuda_fp8.h>\n"
            "__device__ void cast_fp8(__nv_fp8_e4m3 a, __nv_fp8_e5m2 b) {\n"
            "    (void)a; (void)b;\n"
            "}\n"
        ),
    ),
    BenchmarkCase(
        case_id="fp8_001_nv_cvt_float_to_fp8",
        category="positive",
        filename="fp8_cvt.cu",
        target="rdna",
        expected_rules=("CF-FP8-001",),
        source="__device__ unsigned char cvt(float x) {\n    return __nv_cvt_float_to_fp8(x, 0, 0);\n}\n",
    ),
    # ---- CF-ROCM-001: Deprecated ROCm 7.x wavefront size macro ----
    BenchmarkCase(
        case_id="rocm_001_wavefront_size_macro",
        category="positive",
        filename="rocm_macro.cu",
        target="cdna",
        expected_rules=("CF-ROCM-001",),
        source=(
            "#if __AMDGCN_WAVEFRONT_SIZE__ == 64\n"
            "constexpr int W = __AMDGCN_WAVEFRONT_SIZE;\n"
            "#endif\n"
        ),
    ),
    BenchmarkCase(
        case_id="rocm_001_wavefront_size_rdna",
        category="positive",
        filename="rocm_macro_rdna.cu",
        target="rdna",
        expected_rules=("CF-ROCM-001",),
        source="constexpr int kWave = __AMDGCN_WAVEFRONT_SIZE;\n",
    ),
    # ---- CF-ATTR-001: __launch_bounds__(maxThreads, minBlocks) 2nd arg semantics ----
    BenchmarkCase(
        case_id="attr_001_two_arg_launch_bounds_cdna",
        category="positive",
        filename="launch_bounds.cu",
        target="cdna",
        expected_rules=("CF-ATTR-001",),
        source="__global__ __launch_bounds__(256, 2) void k(float* out) { out[0] = 1.0f; }\n",
    ),
    BenchmarkCase(
        case_id="attr_001_two_arg_launch_bounds_rdna",
        category="positive",
        filename="launch_bounds_rdna.cu",
        target="rdna",
        expected_rules=("CF-ATTR-001",),
        source="__global__ __launch_bounds__(128, 4) void k(float* out) { out[0] = 1.0f; }\n",
    ),
    # ---- CF-PTX-001: Inline PTX assembly ----
    BenchmarkCase(
        case_id="ptx_001_mov_laneid_cdna",
        category="positive",
        filename="ptx_asm.cu",
        target="cdna",
        expected_rules=("CF-PTX-001",),
        source=(
            "__device__ unsigned ptx_lane() {\n"
            '    unsigned r; asm("mov.u32 %0, %%laneid;" : "=r"(r)); return r;\n'
            "}\n"
        ),
    ),
    BenchmarkCase(
        case_id="ptx_001_bar_sync_rdna",
        category="positive",
        filename="ptx_bar.cu",
        target="rdna",
        expected_rules=("CF-PTX-001",),
        source='__device__ void barrier() {\n    asm volatile("bar.sync 0;");\n}\n',
    ),
    # ---- CF-WMMA-001: Tensor Core headers / APIs / instructions ----
    BenchmarkCase(
        case_id="wmma_001_header_and_namespace",
        category="positive",
        filename="wmma.cu",
        target="cdna",
        expected_rules=("CF-WMMA-001",),
        source=(
            "#include <mma.h>\n"
            "__global__ void gemm() {\n"
            "    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half, nvcuda::wmma::row_major> a;\n"
            "}\n"
        ),
    ),
    BenchmarkCase(
        case_id="wmma_001_mma_sync_ptx",
        category="positive",
        filename="mma_ptx.cu",
        target="rdna",
        expected_rules=("CF-WMMA-001", "CF-PTX-001"),
        source=(
            "__device__ void mma_op() {\n"
            '    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0}, {%1};");\n'
            "}\n"
        ),
    ),
    # ---- CF-CG-001: Sub-warp cooperative_groups::tiled_partition<32|16> ----
    BenchmarkCase(
        case_id="cg_001_tiled_partition_32_and_16",
        category="positive",
        filename="cg.cu",
        target="cdna",
        expected_rules=("CF-CG-001",),
        source=(
            "__global__ void cg_k() {\n"
            "    auto b = cooperative_groups::this_thread_block();\n"
            "    auto t32 = cooperative_groups::tiled_partition<32>(b);\n"
            "    auto t16 = cg::tiled_partition<16>(b);\n"
            "    (void)t32; (void)t16;\n"
            "}\n"
        ),
    ),
    BenchmarkCase(
        case_id="cg_001_tiled_partition_8_rdna",
        category="positive",
        filename="cg_rdna.cu",
        target="rdna",
        expected_rules=("CF-CG-001",),
        source=(
            "__global__ void cg_small() {\n"
            "    auto t8 = cooperative_groups::tiled_partition<8>(cooperative_groups::this_thread_block());\n"
            "    (void)t8;\n"
            "}\n"
        ),
    ),
    # ---- CF-LIB-001: CUDA libraries, TF32, and unsupported nvcc flags ----
    BenchmarkCase(
        case_id="lib_001_cudnn_cublaslt_nccl",
        category="positive",
        filename="libs.cu",
        target="cdna",
        expected_rules=("CF-LIB-001",),
        source=(
            "#include <cudnn.h>\n"
            "#include <cublasLt.h>\n"
            "#include <cufft.h>\n"
            "#include <curand_kernel.h>\n"
            "#include <nccl.h>\n"
            "void init(cudaResourceDesc* d) { cublasSetMathMode(nullptr, CUBLAS_TF32_TENSOR_OP_MATH); (void)d; }\n"
        ),
    ),
    BenchmarkCase(
        case_id="lib_001_cmake_nvcc_flags",
        category="positive",
        filename="CMakeLists.txt",
        target="rdna",
        expected_rules=("CF-LIB-001",),
        source='set(CMAKE_CUDA_FLAGS "--use_fast_math -gencode arch=compute_80,code=sm_80")\n',
    ),
    # ---- Negative Controls (Adversarial False-Positive Traps) ----
    BenchmarkCase(
        case_id="neg_valid_wave32_under_rdna_target",
        category="negative_control",
        filename="rdna_wave32_ok.cu",
        target="rdna",
        expected_rules=(),
        source=(
            "#define WARP_SIZE 32\n"
            "__global__ void w32_ok(int* out, int p) {\n"
            "    int val = threadIdx.x;\n"
            "    uint32_t m = __ballot_sync(0xFFFFFFFF, p);\n"
            "    int cnt = __popc(m);\n"
            "    uint32_t bit = (1u << (threadIdx.x & 31));\n"
            "    for (int offset = 16; offset > 0; offset >>= 1) {\n"
            "        val += __shfl_down_sync(0xFFFFFFFF, val, offset);\n"
            "    }\n"
            "    out[threadIdx.x] = val + cnt + (int)bit;\n"
            "}\n"
        ),
        notes="Wave32 primitives are valid on RDNA (Wave32) when targeting --target rdna.",
    ),
    BenchmarkCase(
        case_id="neg_texture_under_rdna_target",
        category="negative_control",
        filename="rdna_tex_ok.cu",
        target="rdna",
        expected_rules=(),
        source=(
            "__global__ void tex_ok(cudaTextureObject_t tex, float* out) {\n"
            "    out[0] = tex2D<float>(tex, 0.5f, 0.5f);\n"
            "}\n"
        ),
        notes="RDNA GPUs support hardware textures; CF-CDNA-001 only targets CDNA/all.",
    ),
    BenchmarkCase(
        case_id="neg_dual_platform_hip_platform_amd_guard",
        category="negative_control",
        filename="dual_hip.cu",
        target="cdna",
        expected_rules=(),
        source=(
            "__device__ int warp_sum(int val) {\n"
            "#ifdef __HIP_PLATFORM_AMD__\n"
            "    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {\n"
            "        val += __shfl_down(val, offset);\n"
            "    }\n"
            "#else\n"
            "    for (int offset = 16; offset > 0; offset >>= 1) {\n"
            "        val += __shfl_down_sync(0xFFFFFFFF, val, offset);\n"
            "    }\n"
            "#endif\n"
            "    return val;\n"
            "}\n"
        ),
        notes="Already guarded dual-platform AMD/CUDA branch.",
    ),
    BenchmarkCase(
        case_id="neg_dual_platform_ggml_use_hip_guard",
        category="negative_control",
        filename="dual_ggml_hip.cuh",
        target="cdna",
        expected_rules=(),
        source=(
            "#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)\n"
            "__device__ void prefetch_nv(const void* p) {\n"
            '    asm volatile("prefetch.global.L2 [%0];" :: "l"(p));\n'
            "}\n"
            "#endif\n"
        ),
    ),
    BenchmarkCase(
        case_id="neg_host_bitmath_32",
        category="negative_control",
        filename="host_math.cu",
        target="cdna",
        expected_rules=(),
        source=(
            "int align_batch(int batch_size) {\n"
            "    int aligned = (batch_size & 31);\n"
            "    int chunks = batch_size >> 5;\n"
            "    int rem = batch_size % 32;\n"
            "    int groups = batch_size / 32;\n"
            "    return aligned + chunks + rem + groups;\n"
            "}\n"
        ),
    ),
    BenchmarkCase(
        case_id="neg_device_non_warp_bitmath",
        category="negative_control",
        filename="dev_quant_bits.cu",
        target="cdna",
        expected_rules=(),
        source=(
            "__global__ void unpack(int width, int height, int stride_bytes, unsigned qh, int* out) {\n"
            "    int w = (width & 31);\n"
            "    int h = (height >> 5);\n"
            "    int q = (qh >> 5) & 0x00001000;\n"
            "    if (stride_bytes % 32 != 0) { out[0] = w + h + q; }\n"
            "}\n"
        ),
    ),
    BenchmarkCase(
        case_id="neg_warp_size_runtime_guarded_ternary",
        category="negative_control",
        filename="subwarp_ternary.cu",
        target="cdna",
        expected_rules=(),
        source=(
            "__device__ void subwarp(int lane) {\n"
            "    const int warp_size = warpSize;\n"
            "    const int sub = warp_size > 32 ? lane / 32 : 0;\n"
            "    const int slane = warp_size > 32 ? lane % 32 : lane;\n"
            "    (void)sub; (void)slane;\n"
            "}\n"
        ),
    ),
    BenchmarkCase(
        case_id="neg_64bit_masks_and_warpSize_reduce",
        category="negative_control",
        filename="wave64_safe_masks.cu",
        target="cdna",
        expected_rules=(),
        source=(
            "__device__ float safe_ops(float val, int pred) {\n"
            "    uint64_t m = __ballot_sync(0xFFFFFFFFFFFFFFFFULL, pred);\n"
            "    int any_v = __any_sync(~0ULL, pred);\n"
            "    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {\n"
            "        val += __shfl_down_sync(0xFFFFFFFFFFFFFFFFULL, val, offset);\n"
            "    }\n"
            "    return val + (float)any_v + (float)(m & 1ULL);\n"
            "}\n"
        ),
    ),
    BenchmarkCase(
        case_id="neg_64bit_popcll_ballot_and_1ull_shift",
        category="negative_control",
        filename="wave64_safe_ballot.cu",
        target="cdna",
        expected_rules=(),
        source=(
            "__device__ int safe_ballot(int pred, unsigned lane) {\n"
            "    unsigned long long m = __ballot(pred);\n"
            "    uint64_t bit = (1ULL << lane);\n"
            "    return __popcll(m) + __ffsll(m) + (int)(bit & 1ULL);\n"
            "}\n"
        ),
    ),
    BenchmarkCase(
        case_id="neg_amdgpu_inline_asm_v_dot2",
        category="negative_control",
        filename="amd_isa.cu",
        target="cdna",
        expected_rules=(),
        source=(
            "__device__ void amd_dot(float& acc, int v, int u) {\n"
            '    asm volatile("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(acc) : "v"(v), "v"(u));\n'
            "}\n"
        ),
    ),
    BenchmarkCase(
        case_id="neg_custom_mask_typedef_shift",
        category="negative_control",
        filename="custom_mask_t.cu",
        target="cdna",
        expected_rules=(),
        source=(
            "typedef uint64_t ggml_cuda_thread_mask_t;\n"
            "__device__ ggml_cuda_thread_mask_t lane_mask(int lane) {\n"
            "    return ((ggml_cuda_thread_mask_t)1 << lane);\n"
            "}\n"
        ),
    ),
    BenchmarkCase(
        case_id="neg_comments_and_strings_ignored",
        category="negative_control",
        filename="comments_strings.cu",
        target="cdna",
        expected_rules=(),
        source=(
            "// #define WARP_SIZE 32\n"
            "/* asm volatile(\"bar.sync 0;\"); #include <cudnn.h> */\n"
            '#include "cutlass/arch/mma.h"\n'
            'const char* doc = "Previously used __shfl_down_sync(0xFFFFFFFF, x, 16), TF32, and __nv_fp8_e4m3";\n'
        ),
    ),
    BenchmarkCase(
        case_id="neg_portable_hip_apis_and_syncwarp",
        category="negative_control",
        filename="portable_hip.cu",
        target="cdna",
        expected_rules=(),
        source=(
            "#include <hip/hip_runtime.h>\n"
            "#include <rocwmma/rocwmma.hpp>\n"
            "__global__ __launch_bounds__(256) void ok_k(hipResourceDesc* desc) {\n"
            "    __syncwarp();\n"
            "    __syncwarp(0xFFFFFFFF);\n"
            "    auto tile = cooperative_groups::tiled_partition<64>(cooperative_groups::this_thread_block());\n"
            "    (void)desc; (void)tile;\n"
            "}\n"
        ),
    ),
    BenchmarkCase(
        case_id="neg_inline_crossfire_ignore",
        category="negative_control",
        filename="inline_ignore.cu",
        target="cdna",
        expected_rules=(),
        source=(
            "__device__ void suppressed(int val) {\n"
            "    uint32_t m = __activemask(); // crossfire-ignore\n"
            "    val = __shfl_down_sync(0xFFFFFFFF, val, 1); // crossfire-ignore: CF-W64-002\n"
            "    (void)m; (void)val;\n"
            "}\n"
        ),
    ),
    BenchmarkCase(
        case_id="neg_cmake_commented_nvcc_flags",
        category="negative_control",
        filename="CMakeLists.txt",
        target="cdna",
        expected_rules=(),
        source=(
            "# Previously: set(CMAKE_CUDA_FLAGS \"--use_fast_math -gencode arch=compute_80,code=sm_80\")\n"
            "find_package(hip REQUIRED)\n"
        ),
    ),
)


def run_accuracy_benchmark(corpus: tuple[BenchmarkCase, ...] = CORPUS) -> dict[str, Any]:
    """Evaluate the auditor across all labeled benchmark cases and compute metrics."""
    start = time.perf_counter()
    all_rules = list(_RULE_CATALOG.keys())
    counts: dict[str, dict[str, int]] = {
        rid: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for rid in all_rules
    }
    case_details: list[dict[str, Any]] = []

    for case in corpus:
        findings = audit_source(case.source, case.filename, target=case.target)
        predicted = sorted({f.rule_id for f in findings})
        expected = sorted(set(case.expected_rules))

        pred_set = set(predicted)
        exp_set = set(expected)

        for rid in all_rules:
            in_exp = rid in exp_set
            in_pred = rid in pred_set
            if in_exp and in_pred:
                counts[rid]["tp"] += 1
            elif not in_exp and in_pred:
                counts[rid]["fp"] += 1
            elif in_exp and not in_pred:
                counts[rid]["fn"] += 1
            else:
                counts[rid]["tn"] += 1

        case_details.append({
            "case_id": case.case_id,
            "category": case.category,
            "target": case.target,
            "expected": expected,
            "predicted": predicted,
            "exact_match": pred_set == exp_set,
        })

    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

    per_rule: dict[str, dict[str, Any]] = {}
    total_tp = total_fp = total_fn = total_tn = 0
    for rid in all_rules:
        tp = counts[rid]["tp"]
        fp = counts[rid]["fp"]
        fn = counts[rid]["fn"]
        tn = counts[rid]["tn"]
        total_tp += tp
        total_fp += fp
        total_fn += fn
        total_tn += tn
        precision = tp / (tp + fp) if (tp + fp) else 1.0
        recall = tp / (tp + fn) if (tp + fn) else 1.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        per_rule[rid] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "fpr": round(fpr, 4),
        }

    overall_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 1.0
    overall_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 1.0
    overall_f1 = (
        2 * overall_precision * overall_recall / (overall_precision + overall_recall)
        if (overall_precision + overall_recall)
        else 0.0
    )
    overall_fpr = total_fp / (total_fp + total_tn) if (total_fp + total_tn) else 0.0
    exact_matches = sum(1 for c in case_details if c["exact_match"])

    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "total_cases": len(corpus),
        "positive_cases": sum(1 for c in corpus if c.category == "positive"),
        "negative_control_cases": sum(1 for c in corpus if c.category == "negative_control"),
        "rules_covered": len(all_rules),
        "exact_case_matches": exact_matches,
        "runtime_ms": elapsed_ms,
        "summary": {
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
            "tn": total_tn,
            "precision": round(overall_precision, 4),
            "recall": round(overall_recall, 4),
            "f1": round(overall_f1, 4),
            "fpr": round(overall_fpr, 4),
        },
        "per_rule": per_rule,
        "cases": case_details,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Crossfire Wave64 accuracy benchmark.")
    parser.add_argument(
        "--output",
        default=str(REPO_ROOT / "benchmarks" / "accuracy_results.json"),
        help="Output JSON path (default: benchmarks/accuracy_results.json)",
    )
    args = parser.parse_args(argv)

    report = run_accuracy_benchmark()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    s = report["summary"]
    print(
        f"Cases: {report['total_cases']} ({report['positive_cases']} pos, "
        f"{report['negative_control_cases']} neg) | Exact match: "
        f"{report['exact_case_matches']}/{report['total_cases']} | "
        f"Precision: {s['precision']:.4f} | Recall: {s['recall']:.4f} | "
        f"F1: {s['f1']:.4f} | FPR: {s['fpr']:.4f} | Output: {out_path}"
    )
    return 0 if (s["fp"] == 0 and s["fn"] == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
