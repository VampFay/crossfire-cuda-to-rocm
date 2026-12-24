"""Curated ROCm/HIP API reference chunks packaged with crossfire-rocm."""

from __future__ import annotations

from typing import Any

CURATED_CHUNKS: list[dict[str, Any]] = [
    # ---- hip_runtime ----
    {
        "id": "hip_runtime_malloc",
        "text": """# hipMalloc — Allocate memory on AMD GPU

## Signature
```c
hipError_t hipMalloc(void** ptr, size_t size);
```

## Description
Allocates `size` bytes of linear memory on the AMD GPU device. Returns a pointer in `*ptr`.

Equivalent to: `cudaMalloc`

## Example
```c
float* d_data;
hipMalloc(&d_data, N * sizeof(float));
```

## Common errors
- `hipErrorMemoryAllocation`: out of memory
- `hipErrorInvalidValue`: ptr is NULL or size is 0""",
        "metadata": {"source": "rocm_docs", "category": "hip_runtime", "api": "hipMalloc"},
    },
    {
        "id": "hip_runtime_free",
        "text": """# hipFree — Free GPU memory

## Signature
```c
hipError_t hipFree(void* ptr);
```

Equivalent to: `cudaFree`""",
        "metadata": {"source": "rocm_docs", "category": "hip_runtime", "api": "hipFree"},
    },
    {
        "id": "hip_runtime_memcpy",
        "text": """# hipMemcpy — Copy memory between host and device

## Signature
```c
hipError_t hipMemcpy(void* dst, const void* src, size_t size, hipMemcpyKind kind);
```

## hipMemcpyKind values
- `hipMemcpyHostToHost` = 0
- `hipMemcpyHostToDevice` = 1
- `hipMemcpyDeviceToHost` = 2
- `hipMemcpyDeviceToDevice` = 3
- `hipMemcpyDefault` = 4 (auto-detect)

Equivalent to: `cudaMemcpy` with `cudaMemcpyHostToDevice` etc.""",
        "metadata": {"source": "rocm_docs", "category": "hip_runtime", "api": "hipMemcpy"},
    },
    {
        "id": "hip_launch_kernel",
        "text": """# hipLaunchKernelGGL — Launch a GPU kernel

## Signature
```c
template<typename... Args>
void hipLaunchKernelGGL(
    void(*kernel)(Args...),
    dim3 gridDim, dim3 blockDim,
    size_t sharedMem, hipStream_t stream,
    Args... args
);
```

## Description
Launches a GPU kernel with the given grid/block configuration. Equivalent to CUDA's `kernel<<<gridDim, blockDim, sharedMem, stream>>>(args)` syntax.

## Example
```c
// CUDA: my_kernel<<<blocks, threads, 0, stream>>>(arg1, arg2);
// ROCm:
hipLaunchKernelGGL(my_kernel, dim3(blocks), dim3(threads), 0, stream, arg1, arg2);
```

If sharedMem and stream are 0, you can use:
```c
hipLaunchKernelGGL(my_kernel, dim3(blocks), dim3(threads), 0, 0, arg1, arg2);
```""",
        "metadata": {"source": "rocm_docs", "category": "hip_runtime", "api": "hipLaunchKernelGGL"},
    },
    {
        "id": "hip_sync",
        "text": """# hipDeviceSynchronize — Wait for all GPU work to complete

## Signature
```c
hipError_t hipDeviceSynchronize(void);
```

Equivalent to: `cudaDeviceSynchronize`""",
        "metadata": {"source": "rocm_docs", "category": "hip_runtime", "api": "hipDeviceSynchronize"},
    },
    {
        "id": "hip_streams",
        "text": """# hipStream_t — Asynchronous execution streams

## API
- `hipStreamCreate(hipStream_t* stream)` — create a stream
- `hipStreamDestroy(hipStream_t stream)` — destroy a stream
- `hipStreamSynchronize(hipStream_t stream)` — wait for all work in stream
- `hipStreamWaitEvent(hipStream_t stream, hipEvent_t event)` — wait for event

Equivalent to: `cudaStream*` family""",
        "metadata": {"source": "rocm_docs", "category": "hip_runtime", "api": "hipStream"},
    },
    {
        "id": "hip_events",
        "text": """# hipEvent_t — Timing events

## API
- `hipEventCreate(hipEvent_t* event)`
- `hipEventRecord(hipEvent_t event, hipStream_t stream = 0)`
- `hipEventSynchronize(hipEvent_t event)`
- `hipEventElapsedTime(float* ms, hipEvent_t start, hipEvent_t stop)`

Equivalent to: `cudaEvent*` family""",
        "metadata": {"source": "rocm_docs", "category": "hip_runtime", "api": "hipEvent"},
    },
    {
        "id": "hip_warp_shuffle",
        "text": """# Warp Shuffle & Ballot Primitives (Wave64-Safe HIP for MI300X / CDNA)

AMD Instinct GPUs (CDNA / MI300X) execute **Wave64 (`warpSize == 64`)**, NOT NVIDIA's 32-thread warp!
Never leave CUDA Wave32 assumptions (`offset = 16`, `WARP_SIZE 32`, `0xFFFFFFFF`, or `uint32_t` masks) unchanged.

## Rules for Wave64-Safe HIP
1. Use `warpSize` instead of hardcoded `32` or `16`:
   - Reduction loop: `for (int offset = warpSize / 2; offset > 0; offset /= 2)`
   - Lane/warp indices: `int lane = tid % warpSize; int warp = tid / warpSize;`
2. Use 64-bit masks (`uint64_t`) for `__ballot_sync` and all `*_sync` lane masks:
   - Full-wave mask: `0xFFFFFFFFFFFFFFFFULL` or `~0ULL` (NOT `0xFFFFFFFF`, which omits lanes 32–63)
   - Ballot return type: `uint64_t mask = __ballot_sync(0xFFFFFFFFFFFFFFFFULL, pred);` (NOT `unsigned int`)
3. Supported primitives:
   - `__shfl_sync(mask, val, srcLane)`
   - `__shfl_up_sync(mask, val, delta)`
   - `__shfl_down_sync(mask, val, delta)`
   - `__shfl_xor_sync(mask, val, laneMask)`
   - `__any_sync(mask, pred)`
   - `__all_sync(mask, pred)`
   - `__ballot_sync(mask, pred)` (returns `uint64_t` on Wave64)

## Wave64-Safe Example
```c
__device__ float warp_reduce(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFFFFFFFFFFULL, val, offset);
    }
    return val;
}

__device__ uint64_t active_ballot(int pred) {
    return __ballot_sync(~0ULL, pred);
}
```""",
        "metadata": {"source": "rocm_docs", "category": "hip_runtime", "api": "warp_shuffle"},
    },
    {
        "id": "hip_shared_memory",
        "text": """# Shared Memory in HIP

HIP uses the same `__shared__` qualifier as CUDA:
```c
__shared__ float shared[TILE_SIZE];
```

`__syncthreads()` and `__threadfence()` also work identically.

No translation needed for shared memory declarations.""",
        "metadata": {"source": "rocm_docs", "category": "hip_runtime", "api": "shared_memory"},
    },

    # ---- hipBLAS ----
    {
        "id": "hipblas_overview",
        "text": """# hipBLAS — AMD BLAS library (replaces cuBLAS)

## Header
```c
#include <hipblas/hipblas.h>
```

## Handle management
- `hipblasHandle_t` (replaces `cublasHandle_t`)
- `hipblasCreate(hipblasHandle_t* handle)` (replaces `cublasCreate`)
- `hipblasDestroy(hipblasHandle_t handle)` (replaces `cublasDestroy`)

## Operations
- `hipblasSgemm(handle, transa, transb, m, n, k, &alpha, A, lda, B, ldb, &beta, C, ldc)`
- `hipblasDgemm` (double precision)
- `hipblasGemmEx` (mixed precision)

## Enum mappings
- `CUBLAS_OP_N` → `HIPBLAS_OP_N`
- `CUBLAS_OP_T` → `HIPBLAS_OP_T`
- `CUBLAS_OP_C` → `HIPBLAS_OP_C`
- `CUBLAS_STATUS_SUCCESS` → `HIPBLAS_STATUS_SUCCESS`

Signatures are 1:1 compatible with cuBLAS — direct substitution works.""",
        "metadata": {"source": "rocm_docs", "category": "hipblas", "api": "overview"},
    },
    {
        "id": "hipblas_sgemm",
        "text": """# hipblasSgemm — Single-precision matrix multiply

## Signature
```c
hipblasStatus_t hipblasSgemm(
    hipblasHandle_t handle,
    hipblasOperation_t transa, hipblasOperation_t transb,
    int m, int n, int k,
    const float* alpha,
    const float* A, int lda,
    const float* B, int ldb,
    const float* beta,
    float* C, int ldc
);
```

Performs: C = alpha * op(A) * op(B) + beta * C

Note: hipBLAS uses column-major order (same as cuBLAS).

CUDA equivalent: `cublasSgemm` — signatures are identical, only the prefix changes.""",
        "metadata": {"source": "rocm_docs", "category": "hipblas", "api": "hipblasSgemm"},
    },

    # ---- MIOpen ----
    {
        "id": "miopen_overview",
        "text": """# MIOpen — AMD Deep Learning library (replaces cuDNN)

## Header
```c
#include <miopen/miopen.h>
```

## Handle management
- `miopenHandle_t` (replaces `cudnnHandle_t`)
- `miopenCreate(miopenHandle_t* handle)` (replaces `cudnnCreate`)
- `miopenDestroy(miopenHandle_t handle)` (replaces `cudnnDestroy`)

## IMPORTANT: API differences from cuDNN
MIOpen is NOT 1:1 with cuDNN. Key differences:
1. Tensor descriptor: `miopenSet4dTensorDescriptor(desc, dataType, n, c, h, w)` — does NOT take format/stride like cuDNN's `cudnnSetTensor4dDescriptor`
2. Convolution forward requires workspace pre-allocation: `miopenConvolutionForwardGetWorkSpaceSize` then allocate
3. Different enum names: `miopenFloat` (vs `CUDNN_DATA_FLOAT`), `miopenTensorNCHW` (vs `CUDNN_TENSOR_NCHW`)
4. Convolution mode: `miopenCrossCorrelation` (vs `CUDNN_CROSS_CORRELATION`)

When translating cuDNN → MIOpen, ALWAYS verify the API signature with the MIOpen docs.""",
        "metadata": {"source": "rocm_docs", "category": "miopen", "api": "overview"},
    },
    {
        "id": "miopen_tensor_descriptor",
        "text": """# miopenSet4dTensorDescriptor — 4D tensor descriptor

## Signature
```c
miopenStatus_t miopenSet4dTensorDescriptor(
    miopenTensorDescriptor_t tensorDesc,
    miopenDataType_t dataType,
    int n, int c, int h, int w
);
```

## cuDNN → MIOpen differences
CUDA:
```c
cudnnSetTensor4dDescriptor(desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, n, c, h, w);
```
ROCm:
```c
miopenSet4dTensorDescriptor(desc, miopenFloat, n, c, h, w);
```

Note: MIOpen assumes NCHW by default — no format parameter needed.
Note: Use `miopenFloat` not `CUDNN_DATA_FLOAT`.""",
        "metadata": {"source": "rocm_docs", "category": "miopen", "api": "miopenSet4dTensorDescriptor"},
    },
    {
        "id": "miopen_convolution_forward",
        "text": """# miopenConvolutionForward — Convolution operation

## Required steps (different from cuDNN!)

1. Initialize convolution descriptor:
```c
miopenConvolutionDescriptor_t conv_desc;
miopenCreateConvolutionDescriptor(&conv_desc);
miopenInitConvolutionDescriptor(conv_desc, miopenCrossCorrelation,
                                 pad_h, pad_w, stride_h, stride_w, dilation_h, dilation_w);
```

2. Get workspace size:
```c
size_t workspace_size;
miopenConvolutionForwardGetWorkSpaceSize(handle,
    input_desc, filter_desc, conv_desc, output_desc, &workspace_size);
void* workspace;
hipMalloc(&workspace, workspace_size);
```

3. Find best algorithm:
```c
int returned_count = 0;
miopenConvAlgoPerf_t perf_results;
miopenFindConvolutionForwardAlgorithm(handle,
    input_desc, d_input, filter_desc, d_filter,
    conv_desc, output_desc, d_output,
    1, &returned_count, &perf_results, workspace, workspace_size, false);
miopenConvFwdAlgorithm_t algo = perf_results.fwd_algo;
```

4. Run convolution:
```c
miopenConvolutionForward(handle, &alpha,
    input_desc, d_input, filter_desc, d_filter,
    conv_desc, algo, &beta,
    output_desc, d_output, workspace, workspace_size);
```

This is significantly different from cuDNN's single-call API.""",
        "metadata": {"source": "rocm_docs", "category": "miopen", "api": "miopenConvolutionForward"},
    },

    # ---- rocPRIM ----
    {
        "id": "rocprim_overview",
        "text": """# rocPRIM — AMD Parallel Primitives (replaces Thrust/CUB)

## Header
```c
#include <rocprim/rocprim.hpp>
```

## Common operations
- `rocprim::reduce` — replaces `thrust::reduce`
- `rocprim::sort` — replaces `thrust::sort`
- `rocprim::scan` — replaces `thrust::exclusive_scan`/`inclusive_scan`
- `rocprim::transform` — replaces `thrust::transform`

## Note on Thrust
HIP actually ships with Thrust support — `thrust::device_vector` etc. work on AMD GPUs.
You can keep Thrust code as-is when porting to ROCm. Use rocPRIM only if you need
lower-level control or better performance.""",
        "metadata": {"source": "rocm_docs", "category": "rocprim", "api": "overview"},
    },

    # ---- PyTorch extensions ----
    {
        "id": "pytorch_extension_porting",
        "text": """# Porting PyTorch CUDA extensions to ROCm

## Include changes
- `#include <ATen/cuda/CUDAContext.h>` → `#include <ATen/hip/HIPContext.h>`
- `#include <cuda_runtime.h>` → `#include <hip/hip_runtime.h>`
- `#include <c10/cuda/CUDAGuard.h>` → `#include <c10/hip/HIPGuard.h>`

## Unchanged APIs
- `torch::Tensor` — same API
- `x.data_ptr<float>()` — same API
- `x.is_cuda()` — returns true for HIP tensors
- `x.device()` — returns `DeviceType::HIP` (but code usually doesn't care)
- `TORCH_CHECK(x.is_cuda(), ...)` — same
- `PYBIND11_MODULE` — same

## Kernel launches
All `kernel<<<>>>` syntax must be converted to `hipLaunchKernelGGL(kernel, ...)`.

## Build system
Use `TORCH_LIBRARY` registration as-is. PyTorch ROCm build transparently
maps CUDA symbols to HIP equivalents for most of the public API.""",
        "metadata": {"source": "rocm_docs", "category": "pytorch", "api": "extension_porting"},
    },

    # ---- Translation reference tables ----
    {
        "id": "translation_table_runtime",
        "text": """# CUDA Runtime API → HIP Runtime API Translation Table

| CUDA | HIP |
|------|-----|
| `cudaMalloc` | `hipMalloc` |
| `cudaFree` | `hipFree` |
| `cudaMemcpy` | `hipMemcpy` |
| `cudaMemset` | `hipMemset` |
| `cudaMallocPitch` | `hipMallocPitch` |
| `cudaMemcpy2D` | `hipMemcpy2D` |
| `cudaDeviceSynchronize` | `hipDeviceSynchronize` |
| `cudaGetLastError` | `hipGetLastError` |
| `cudaError_t` | `hipError_t` |
| `cudaSuccess` | `hipSuccess` |
| `cudaSetDevice` | `hipSetDevice` |
| `cudaGetDeviceCount` | `hipGetDeviceCount` |
| `cudaGetDeviceProperties` | `hipGetDeviceProperties` |
| `cudaStreamCreate` | `hipStreamCreate` |
| `cudaStreamDestroy` | `hipStreamDestroy` |
| `cudaStreamSynchronize` | `hipStreamSynchronize` |
| `cudaEventCreate` | `hipEventCreate` |
| `cudaEventRecord` | `hipEventRecord` |
| `cudaEventSynchronize` | `hipEventSynchronize` |
| `cudaEventElapsedTime` | `hipEventElapsedTime` |
| `cudaHostAlloc` | `hipHostMalloc` |
| `cudaFreeHost` | `hipHostFree` |
| `cudaDeviceReset` | `hipDeviceReset` |
| `cudaMemcpyHostToDevice` | `hipMemcpyHostToDevice` |
| `cudaMemcpyDeviceToHost` | `hipMemcpyDeviceToHost` |
| `cudaMemcpyDeviceToDevice` | `hipMemcpyDeviceToDevice` |""",
        "metadata": {"source": "rocm_docs", "category": "translation_table", "api": "runtime"},
    },
    {
        "id": "translation_table_headers",
        "text": """# Header Translation Table

| CUDA Header | HIP/ROCm Header |
|-------------|-----------------|
| `#include <cuda_runtime.h>` | `#include <hip/hip_runtime.h>` |
| `#include <cuda.h>` | `#include <hip/hip_runtime.h>` |
| `#include <cublas_v2.h>` | `#include <hipblas/hipblas.h>` |
| `#include <cudnn_v2.h>` | `#include <miopen/miopen.h>` |
| `#include <cudnn.h>` | `#include <miopen/miopen.h>` |
| `#include <thrust/device_vector.h>` | `#include <thrust/device_vector.h>` (unchanged — HIP supports Thrust) |
| `#include <curand.h>` | `#include <hiprand/hiprand.h>` |
| `#include <cusparse.h>` | `#include <rocsparse/rocsparse.h>` |
| `#include <cusolver.h>` | `#include <rocsolver/rocsolver.h>` |
| `#include <nvrtc.h>` | `#include <hiprtc/hiprtc.h>` |""",
        "metadata": {"source": "rocm_docs", "category": "translation_table", "api": "headers"},
    },
]
# ============================================================
# Deterministic per-rule & diagnostic-targeted chunk selection
# ============================================================

import re as _re

_CHUNKS_BY_ID: dict[str, dict[str, Any]] = {c["id"]: c for c in CURATED_CHUNKS}

_RULE_ID_TO_CHUNKS: dict[str, tuple[str, ...]] = {
    "CF-W64-001": ("hip_warp_shuffle",),
    "CF-W64-002": ("hip_warp_shuffle",),
    "CF-W64-003": ("hip_warp_shuffle",),
    "CF-W64-004": ("hip_warp_shuffle",),
    "CF-W64-005": ("hip_warp_shuffle",),
    "CF-W64-006": ("hip_warp_shuffle",),
    "CF-W64-007": ("hip_warp_shuffle",),
    "CF-W64-008": ("hip_warp_shuffle",),
    "CF-W64-009": ("hip_warp_shuffle",),
    "CF-MEM-001": ("hip_shared_memory",),
    "CF-MEM-002": ("hip_shared_memory",),
    "CF-CDNA-001": ("translation_table_headers", "hip_warp_shuffle"),
    "CF-CDNA-002": ("hip_warp_shuffle",),
    "CF-CDNA-003": ("hip_warp_shuffle",),
    "CF-LIB-001": ("miopen_overview", "hipblas_overview", "rocprim_overview"),
}

_DIAGNOSTIC_PATTERNS: tuple[tuple[_re.Pattern[str], tuple[str, ...]], ...] = (
    (_re.compile(r"cudnn|miopen", _re.IGNORECASE), ("miopen_tensor_descriptor", "miopen_convolution_forward", "miopen_overview")),
    (_re.compile(r"cublas|hipblas|sgemm|dgemm", _re.IGNORECASE), ("hipblas_sgemm", "hipblas_overview")),
    (_re.compile(r"__shfl|__ballot|__any_sync|__all_sync|__activemask|warpsize|0xffffffff", _re.IGNORECASE), ("hip_warp_shuffle",)),
    (_re.compile(r"<<<|>>>|hiplaunchkernelggl", _re.IGNORECASE), ("hip_launch_kernel",)),
    (_re.compile(r"cudamalloc|hipmalloc", _re.IGNORECASE), ("hip_runtime_malloc", "translation_table_runtime")),
    (_re.compile(r"cudamemcpy|hipmemcpy", _re.IGNORECASE), ("hip_runtime_memcpy", "translation_table_runtime")),
    (_re.compile(r"cudastream|hipstream", _re.IGNORECASE), ("hip_streams",)),
    (_re.compile(r"cudaevent|hipevent", _re.IGNORECASE), ("hip_events",)),
    (_re.compile(r"thrust::|rocprim::|cub::", _re.IGNORECASE), ("rocprim_overview",)),
    (_re.compile(r"aten/cuda|c10/cuda|torch::|pybind11", _re.IGNORECASE), ("pytorch_extension_porting",)),
    (_re.compile(r"no such file|fatal error:.*\.h|cuda_runtime\.h|cublas_v2\.h", _re.IGNORECASE), ("translation_table_headers",)),
    (_re.compile(r"undeclared identifier\s+'?cuda|cuda[A-Z][a-zA-Z0-9_]*", _re.IGNORECASE), ("translation_table_runtime",)),
)

_RULE_TAG_RE = _re.compile(r"\b(CF-[A-Z0-9]+-\d{3})\b")


def extract_rule_ids(text: str) -> list[str]:
    """Extract unique Crossfire audit rule IDs (e.g. CF-W64-001) in order of appearance."""
    seen: list[str] = []
    for match in _RULE_TAG_RE.finditer(text or ""):
        rid = match.group(1)
        if rid not in seen:
            seen.append(rid)
    return seen


def get_targeted_chunks(
    error_text: str,
    *,
    rule_ids: list[str] | None = None,
    max_chunks: int = 2,
) -> list[dict[str, Any]]:
    """Return exact ROCm reference chunks matching failing rule IDs or hipcc diagnostics.

    Deterministic and zero-latency: avoids broad top-k vector search noise in
    the repair loop by selecting only chunks directly implicated by the failure.
    """
    if max_chunks <= 0:
        return []

    selected_ids: list[str] = []
    text = error_text or ""

    # 1. Explicit or embedded Crossfire rule IDs first
    effective_rules = list(rule_ids) if rule_ids else extract_rule_ids(text)
    for rid in effective_rules:
        for cid in _RULE_ID_TO_CHUNKS.get(rid, ()):
            if cid not in selected_ids and cid in _CHUNKS_BY_ID:
                selected_ids.append(cid)

    # 2. hipcc / compiler / runtime diagnostic symbol patterns
    for pattern, chunk_ids in _DIAGNOSTIC_PATTERNS:
        if pattern.search(text):
            for cid in chunk_ids:
                if cid not in selected_ids and cid in _CHUNKS_BY_ID:
                    selected_ids.append(cid)

    return [_CHUNKS_BY_ID[cid] for cid in selected_ids[:max_chunks]]
