// 21_non_pow2_grid.cu — Non-power-of-two grid and block shape edge case
// Difficulty: 0.35 (medium) — tests tail-element bounds with block=65, N=1023, K=33

#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define N 1023
#define BLOCK 65
#define STRIDE 33

__global__ void non_pow2_add(const float* a, const float* b, float* c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        c[idx] = a[idx] + b[idx];
    }
}

int main() {
    size_t bytes = N * sizeof(float);
    float* h_a = (float*)malloc(bytes);
    float* h_b = (float*)malloc(bytes);
    float* h_c = (float*)malloc(bytes);

    for (int i = 0; i < N; i++) {
        h_a[i] = (float)(i % STRIDE);
        h_b[i] = 1.0f;
    }

    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, bytes);
    cudaMalloc(&d_b, bytes);
    cudaMalloc(&d_c, bytes);

    cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice);

    int blocks = (N + BLOCK - 1) / BLOCK;
    non_pow2_add<<<blocks, BLOCK>>>(d_a, d_b, d_c, N);
    cudaDeviceSynchronize();

    cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost);

    float sum = 0.0f;
    float max_err = 0.0f;
    for (int i = 0; i < N; i++) {
        float expected = (float)(i % STRIDE) + 1.0f;
        float err = fabsf(h_c[i] - expected);
        if (err > max_err) max_err = err;
        sum += h_c[i];
    }

    printf("===OUTPUT_BEGIN===\n");
    printf("{\"sum\": %f, \"max_error\": %e, \"status\": \"%s\"}\n",
           sum, max_err, max_err < 1e-5 ? "pass" : "fail");
    printf("===OUTPUT_END===\n");

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    free(h_a);
    free(h_b);
    free(h_c);
    return 0;
}
