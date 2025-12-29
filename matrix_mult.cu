#include "cuda_utils.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define TILE_SIZE 16

// CPU matrix multiplication for verification
void matrixMultCPU(const float *a, const float *b, float *c, int n) {
    for (int row = 0; row < n; row++) {
        for (int col = 0; col < n; col++) {
            float sum = 0.0f;
            for (int k = 0; k < n; k++) {
                sum += a[row * n + k] * b[k * n + col];
            }
            c[row * n + col] = sum;
        }
    }
}

// Naive CUDA kernel for matrix multiplication
__global__ void matrixMultNaive(const float *a, const float *b, float *c, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < n && col < n) {
        float sum = 0.0f;
        for (int k = 0; k < n; k++) {
            sum += a[row * n + k] * b[k * n + col];
        }
        c[row * n + col] = sum;
    }
}

// Optimized CUDA kernel using shared memory
__global__ void matrixMultShared(const float *a, const float *b, float *c, int n) {
    __shared__ float tile_a[TILE_SIZE][TILE_SIZE];
    __shared__ float tile_b[TILE_SIZE][TILE_SIZE];

    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;

    float sum = 0.0f;

    // Loop over tiles
    for (int t = 0; t < (n + TILE_SIZE - 1) / TILE_SIZE; t++) {
        // Load tiles into shared memory
        if (row < n && t * TILE_SIZE + threadIdx.x < n) {
            tile_a[threadIdx.y][threadIdx.x] = a[row * n + t * TILE_SIZE + threadIdx.x];
        } else {
            tile_a[threadIdx.y][threadIdx.x] = 0.0f;
        }

        if (col < n && t * TILE_SIZE + threadIdx.y < n) {
            tile_b[threadIdx.y][threadIdx.x] = b[(t * TILE_SIZE + threadIdx.y) * n + col];
        } else {
            tile_b[threadIdx.y][threadIdx.x] = 0.0f;
        }

        __syncthreads();

        // Compute partial product
        for (int k = 0; k < TILE_SIZE; k++) {
            sum += tile_a[threadIdx.y][k] * tile_b[k][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < n && col < n) {
        c[row * n + col] = sum;
    }
}

int main(int argc, char **argv) {
    // Print device properties
    print_device_properties();

    // Matrix size (n x n)
    int n = 1024;
    if (argc > 1) {
        n = atoi(argv[1]);
    }

    printf("\nMatrix size: %d x %d\n", n, n);

    size_t bytes = n * n * sizeof(float);

    // Host matrices
    float *h_a = (float *)malloc(bytes);
    float *h_b = (float *)malloc(bytes);
    float *h_c = (float *)malloc(bytes);
    float *h_c_cpu = (float *)malloc(bytes);

    // Initialize matrices
    srand(42);
    for (int i = 0; i < n * n; i++) {
        h_a[i] = (float)rand() / RAND_MAX;
        h_b[i] = (float)rand() / RAND_MAX;
    }

    // Device matrices
    float *d_a, *d_b, *d_c;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));

    // Copy data to device
    CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

    // Setup execution configuration
    dim3 threads(TILE_SIZE, TILE_SIZE);
    dim3 blocks((n + TILE_SIZE - 1) / TILE_SIZE, (n + TILE_SIZE - 1) / TILE_SIZE);

    printf("\nGrid size: (%d, %d)\n", blocks.x, blocks.y);
    printf("Block size: (%d, %d)\n", threads.x, threads.y);

    // Warm up
    matrixMultShared<<<blocks, threads>>>(d_a, d_b, d_c, n);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Benchmark naive kernel
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    matrixMultNaive<<<blocks, threads>>>(d_a, d_b, d_c, n);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float naive_time;
    CUDA_CHECK(cudaEventElapsedTime(&naive_time, start, stop));
    printf("\nNaive kernel time: %.2f ms\n", naive_time);

    // Benchmark optimized kernel
    CUDA_CHECK(cudaEventRecord(start));
    matrixMultShared<<<blocks, threads>>>(d_a, d_b, d_c, n);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float shared_time;
    CUDA_CHECK(cudaEventElapsedTime(&shared_time, start, stop));
    printf("Shared memory kernel time: %.2f ms\n", shared_time);
    printf("Speedup: %.2fx\n", naive_time / shared_time);

    // Copy result back
    CUDA_CHECK(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));

    // Verify with CPU (for small matrices)
    if (n <= 512) {
        printf("\nVerifying result with CPU...\n");
        clock_t cpu_start = clock();
        matrixMultCPU(h_a, h_b, h_c_cpu, n);
        clock_t cpu_end = clock();
        double cpu_time = 1000.0 * (cpu_end - cpu_start) / CLOCKS_PER_SEC;
        printf("CPU time: %.2f ms\n", cpu_time);
        printf("GPU speedup over CPU: %.2fx\n", cpu_time / shared_time);

        // Check correctness
        bool correct = true;
        for (int i = 0; i < n * n; i++) {
            if (fabs(h_c[i] - h_c_cpu[i]) > 1e-2) {
                fprintf(stderr, "Mismatch at index %d: GPU=%f, CPU=%f\n", i, h_c[i], h_c_cpu[i]);
                correct = false;
                break;
            }
        }

        if (correct) {
            printf("Verification successful!\n");
        }
    }

    // Cleanup
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    free(h_a);
    free(h_b);
    free(h_c);
    free(h_c_cpu);
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));

    return 0;
}
