// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include "route.cu"

#define CHECK(call) do { cudaError_t err = (call); if (err != cudaSuccess) { \
    fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(err)); exit(1); } } while (0)

// Deliberately simple comparison: one score per thread, ten block reductions.
__global__ void tree(const float* x, const float* bias, int* ids, float* w) {
    __shared__ float score[512], selected[10];
    __shared__ int index[512];
    int t = threadIdx.x, row = blockIdx.x;
    float prob = 1.f / (1.f + expf(-x[row*512 + t]));
    score[t] = prob + bias[t];
    for (int k = 0; k < 10; ++k) {
        index[t] = t;
        __syncthreads();
        for (int d = 256; d; d >>= 1) {
            if (t < d) {
                int a = index[t], b = index[t+d];
                if (score[b] > score[a] || (score[b] == score[a] && b < a)) index[t] = b;
            }
            __syncthreads();
        }
        int winner = index[0];
        __syncthreads();
        if (t == winner) {
            score[t] = -CUDART_INF_F;
            ids[row*10 + k] = t;
            selected[k] = prob;
        }
        __syncthreads();
    }
    if (t < 10) {
        float sum = 0;
        for (int k = 0; k < 10; ++k) sum += selected[k];
        w[row*10 + t] = sum > 0 ? 3.16f * (selected[t] / sum) : 0;
    }
}

int main() {
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("%s sm_%d%d CUDA %d\n", prop.name, prop.major, prop.minor, CUDART_VERSION);
    float x[16*512], bias[512], w[160];
    int ids[160];
    float *dx, *db, *dw;
    int* di;
    CHECK(cudaMalloc(&dx, sizeof(x)));
    CHECK(cudaMalloc(&db, sizeof(bias)));
    CHECK(cudaMalloc(&di, sizeof(ids)));
    CHECK(cudaMalloc(&dw, sizeof(w)));
    cudaEvent_t a, b;
    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));
    std::mt19937 rng(42);
    for (int n : {1, 2, 4, 16}) {
        for (int test = 0; test < 12; ++test) {
            for (int i = 0; i < 512; ++i)
                bias[i] = test == 0 ? 0.f : (int(rng()%2048)-1024)/1024.f;
            for (int i = 0; i < n*512; ++i)
                x[i] = test < 2 ? 0.f : (int(rng()%4096)-2048)/512.f;
            CHECK(cudaMemcpy(dx,x,n*512*sizeof(float),cudaMemcpyHostToDevice));
            CHECK(cudaMemcpy(db,bias,sizeof(bias),cudaMemcpyHostToDevice));
            for (bool fast : {false, true}) {
                auto run = [&] {
                    if (fast) route<<<n,32>>>(dx,db,di,dw);
                    else tree<<<n,512>>>(dx,db,di,dw);
                };
                run();
                CHECK(cudaDeviceSynchronize());
                CHECK(cudaMemcpy(ids,di,n*10*sizeof(int),cudaMemcpyDeviceToHost));
                CHECK(cudaMemcpy(w,dw,n*10*sizeof(float),cudaMemcpyDeviceToHost));
                for (int r = 0; r < n; ++r) {
                    int rank[512];
                    std::iota(rank, rank+512, 0);
                    auto prob = [&](int e) { return 1.f/(1.f+expf(-x[r*512+e])); };
                    std::stable_sort(rank, rank+512, [&](int i, int j) {
                        return prob(i)+bias[i] > prob(j)+bias[j];
                    });
                    float total = 0;
                    for (int k = 0; k < 10; ++k) total += prob(rank[k]);
                    for (int k = 0; k < 10; ++k) {
                        int j = r*10+k;
                        if (ids[j] != rank[k] || !(fabsf(w[j]-3.16f*prob(rank[k])/total) < 2e-6f)) {
                            fprintf(stderr,"Mismatch: n=%d case=%d fast=%d row=%d k=%d\n",n,test,fast,r,k);
                            return 1;
                        }
                    }
                }
                if (test != 11) continue;
                for (int i = 0; i < 100; ++i) run();
                float times[9];
                for (float& us : times) {
                    CHECK(cudaEventRecord(a));
                    for (int i = 0; i < 1000; ++i) run();
                    CHECK(cudaEventRecord(b));
                    CHECK(cudaEventSynchronize(b));
                    CHECK(cudaEventElapsedTime(&us,a,b)); // ms / 1000 launches * 1000 us/ms
                }
                std::sort(times,times+9);
                printf("rows=%d %s median_us=%.3f\n",n,fast ? "warp" : "tree",times[4]);
            }
        }
    }
    puts("PASS: CPU vs both CUDA implementations");
}
