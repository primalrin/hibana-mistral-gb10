// SPDX-License-Identifier: Apache-2.0
// Adapted from sharar-project/hibana, nemotron_moe.cu::route_rows (see NOTICE).
// Changes: independent row blocks, 512 candidates, compact top-10 outputs,
// unsigned sortable keys, explicit signed-zero ties and fused routed scaling.
extern "C" __global__ void route(const float* logits, const float* bias,
                                 int* ids, float* weights) {
    const int lane = threadIdx.x;
    const float* row = logits + blockIdx.x * 512;
    unsigned long long keys[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        int e = lane + 32*j;
        float score = 1.f / (1.f + expf(-row[e])) + bias[e];
        unsigned bits = __float_as_uint(score == 0.f ? 0.f : score);
        unsigned order = bits ^ ((bits >> 31) ? ~0u : 0x80000000u);
        keys[j] = ((unsigned long long)order << 32) | (511u - e);
    }
    int chosen = 0;
    for (int k = 0; k < 10; ++k) {
        unsigned long long best = keys[0];
        #pragma unroll
        for (int j = 1; j < 16; ++j) best = max(best, keys[j]);
        #pragma unroll
        for (int d = 16; d; d >>= 1)
            best = max(best, __shfl_xor_sync(0xffffffffu, best, d));
        if (lane == k) chosen = 511 - (int)(unsigned)best;
        #pragma unroll
        for (int j = 0; j < 16; ++j) if (keys[j] == best) keys[j] = 0;
    }
    float raw = lane < 10 ? 1.f / (1.f + expf(-row[chosen])) : 0.f;
    float sum = raw;
    #pragma unroll
    for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
    if (lane < 10) {
        int index = blockIdx.x * 10 + lane;
        ids[index] = chosen;
        weights[index] = sum > 0.f ? 3.16f * (raw / sum) : 0.f;
    }
}
