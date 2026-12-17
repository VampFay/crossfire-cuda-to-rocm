// 22_ballot_64bit.cu — Wave64-safe 64-bit __ballot_sync mask reduction
// Difficulty: 0.75 (hard) — tests 64-bit ballot mask and non-power-of-two grid/block

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>

#define N 1023
#define BLOCK 65

__global__ void count_multiples_of_3(int n, int* out_count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    bool match = (idx < n) && ((idx % 3) == 0);

    // 64-bit mask preserves all 64 lanes on CDNA/Wave64 and all 32 lanes on CUDA
    uint64_t mask = (uint64_t)__ballot_sync(~0ULL, match);
    int lane = threadIdx.x % warpSize;
    if (lane == 0) {
        atomicAdd(out_count, (int)__popcll((unsigned long long)mask));
    }
}

int main() {
    int* d_count = NULL;
    int h_count = 0;
    cudaMalloc(&d_count, sizeof(int));
    cudaMemset(d_count, 0, sizeof(int));

    int blocks = (N + BLOCK - 1) / BLOCK;
    count_multiples_of_3<<<blocks, BLOCK>>>(N, d_count);
    cudaDeviceSynchronize();

    cudaMemcpy(&h_count, d_count, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_count);

    int expected = (N + 2) / 3;
    int diff = h_count - expected;
    if (diff < 0) diff = -diff;

    printf("===OUTPUT_BEGIN===\n");
    printf("{\"count\": %d, \"expected\": %d, \"max_error\": %d, \"status\": \"%s\"}\n",
           h_count, expected, diff, diff == 0 ? "pass" : "fail");
    printf("===OUTPUT_END===\n");

    return 0;
}
