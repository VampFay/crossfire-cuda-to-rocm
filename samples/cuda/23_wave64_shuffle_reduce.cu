// 23_wave64_shuffle_reduce.cu — Wave64-safe warp-shuffle reduction across 64 lanes
// Difficulty: 0.85 (hard) — tests warpSize/2 shuffle stride and non-power-of-two N=1023

#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define N 1023
#define BLOCK 65

__device__ float warp_reduce_sum(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(~0ULL, val, offset);
    }
    return val;
}

__global__ void reduce_non_pow2(const float* input, float* out_sum, int n) {
    __shared__ float warp_totals[64];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float val = (idx < n) ? input[idx] : 0.0f;

    val = warp_reduce_sum(val);

    int lane = threadIdx.x % warpSize;
    int warp_id = threadIdx.x / warpSize;
    int num_warps = (blockDim.x + warpSize - 1) / warpSize;

    if (lane == 0) {
        warp_totals[warp_id] = val;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float block_sum = 0.0f;
        for (int w = 0; w < num_warps; w++) {
            block_sum += warp_totals[w];
        }
        atomicAdd(out_sum, block_sum);
    }
}

int main() {
    size_t bytes = N * sizeof(float);
    float* h_in = (float*)malloc(bytes);
    for (int i = 0; i < N; i++) h_in[i] = 1.0f;

    float *d_in, *d_sum;
    cudaMalloc(&d_in, bytes);
    cudaMalloc(&d_sum, sizeof(float));
    cudaMemcpy(d_in, h_in, bytes, cudaMemcpyHostToDevice);
    cudaMemset(d_sum, 0, sizeof(float));

    int blocks = (N + BLOCK - 1) / BLOCK;
    reduce_non_pow2<<<blocks, BLOCK>>>(d_in, d_sum, N);
    cudaDeviceSynchronize();

    float h_sum = 0.0f;
    cudaMemcpy(&h_sum, d_sum, sizeof(float), cudaMemcpyDeviceToHost);

    float expected = (float)N;
    float err = fabsf(h_sum - expected);

    printf("===OUTPUT_BEGIN===\n");
    printf("{\"sum\": %f, \"expected\": %f, \"max_error\": %e, \"status\": \"%s\"}\n",
           h_sum, expected, err, err < 1e-3 ? "pass" : "fail");
    printf("===OUTPUT_END===\n");

    cudaFree(d_in);
    cudaFree(d_sum);
    free(h_in);
    return 0;
}
