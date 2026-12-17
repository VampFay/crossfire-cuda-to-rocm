// 09_hello_world.cu — Minimal CUDA hello world
// Difficulty: 0.05 (easiest)

#include <cuda_runtime.h>
#include <stdio.h>

__global__ void hello_kernel(int* verified_threads) {
    // Thread 0 of block 0 prints and records deterministic verification state
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        printf("Hello from GPU! Thread %d of block %d\n", threadIdx.x, blockIdx.x);
        *verified_threads = 1;
    }
}

int main() {
    printf("Hello from CPU!\n");

    int* d_verified = NULL;
    int h_verified = 0;
    cudaMalloc(&d_verified, sizeof(int));
    cudaMemset(d_verified, 0, sizeof(int));

    hello_kernel<<<1, 1>>>(d_verified);
    cudaDeviceSynchronize();

    cudaMemcpy(&h_verified, d_verified, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_verified);

    printf("===OUTPUT_BEGIN===\n");
    printf("{\"verified_threads\": %d, \"status\": \"%s\"}\n",
           h_verified, h_verified == 1 ? "pass" : "fail");
    printf("===OUTPUT_END===\n");

    return 0;
}
