// SPDX-License-Identifier: Apache-2.0
// Nano decoder. One batch row is one sequence; head and channel dimensions
// are fixed by the checkpoint. All state, sums and activations are FP32.
using bf = unsigned short;
using byte = unsigned char;
__device__ float f32(bf x) { return __uint_as_float(unsigned(x) << 16); }
__device__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
__device__ float act(float x) {
    float y = x > 0 ? 16.f * tanhf(x / 16.f) : 0.f;
    return y * y;
}
__device__ float warp_sum(float x) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}
__device__ float block_sum(float x) {
    __shared__ float sums[32];
    int t = threadIdx.x;
    x = warp_sum(x);
    if (!(t % 32)) sums[t / 32] = x;
    __syncthreads();
    return warp_sum(t % 32 < blockDim.x / 32 ? sums[t % 32] : 0.f);
}
extern "C" __global__ void embed_one(const bf *table, const int *ids, float *out) {
    int i=blockIdx.x*256+threadIdx.x, b=blockIdx.y;
    out[b*3072+i]=f32(table[ids[b]*3072+i]);
}
extern "C" __global__ void embed(const bf *table, const int *ids, float *streams) {
    int d = blockIdx.x * blockDim.x + threadIdx.x, b = blockIdx.y;
    float x = f32(table[ids[b]*3072 + d]);
    for (int i = 0; i < 3; ++i) streams[(b*3+i)*3072+d] = x;
}
// Broadcast each coalesced BF16 load across B independent input vectors.
template<int B> __device__ void dense(const bf *w, const float *x, float *y,
                                      int rows, int cols, int activate) {
    int r = blockIdx.x * (blockDim.x/32) + threadIdx.x/32;
    if (r >= rows) return;
    float acc[B] = {};
    for (int j = (threadIdx.x%32)*4; j < cols; j += 128) {
        uint2 a = *reinterpret_cast<const uint2*>(w + r*cols+j);
        #pragma unroll
        for (int b = 0; b < B; ++b) {
            float4 v = *reinterpret_cast<const float4*>(x + b*cols+j);
            acc[b] += f32(a.x)*v.x + f32(a.x>>16)*v.y + f32(a.y)*v.z + f32(a.y>>16)*v.w;
        }
    }
    #pragma unroll
    for (int b = 0; b < B; ++b) {
        float dot = warp_sum(acc[b]);
        if (!(threadIdx.x%32)) y[b*rows+r] = activate ? act(dot) : dot;
    }
}
#define DENSE(B) extern "C" __global__ void dense##B(const bf *w, const float *x, float *y, int m, int n, int a) { dense<B>(w,x,y,m,n,a); }
DENSE(1)
DENSE(2)
DENSE(4)
DENSE(8)
DENSE(3)
DENSE(6)
DENSE(12)
DENSE(16)
// Optional symmetric weight-only quantization, one FP32 scale per output row.
extern "C" __global__ void pack8(const bf *w, signed char *q, float *sc, int cols) {
    int r = blockIdx.x, t = threadIdx.x;
    float m = 0.f;
    for (int j=t; j<cols; j+=256) m = fmaxf(m, fabsf(f32(w[r*cols+j])));
    for (int d=16; d; d>>=1) m = fmaxf(m, __shfl_xor_sync(0xffffffff,m,d));
    __shared__ float maxima[8];
    if (!(t%32)) maxima[t/32] = m;
    __syncthreads();
    for (int j=0; j<8; ++j) m = fmaxf(m, maxima[j]);
    float scale = m > 0 ? m/127.f : 1.f;
    if (!t) sc[r] = scale;
    for (int j=t; j<cols; j+=256) q[r*cols+j] = __float2int_rn(f32(w[r*cols+j])/scale);
}
template<int B> __device__ void quant_dot(const char4 *w, const float *sc, const float4 *x,
                                         float *y, int rows, int cols, int activate) {
    int r = blockIdx.x*4 + threadIdx.x/32;
    if (r >= rows) return;
    float acc[B] = {};
    for (int j=threadIdx.x%32; j<cols/4; j+=32) {
        char4 a = w[r*(cols/4)+j];
        #pragma unroll
        for (int b=0; b<B; ++b) {
            float4 v = x[b*(cols/4)+j];
            acc[b] += a.x*v.x + a.y*v.y + a.z*v.z + a.w*v.w;
        }
    }
    #pragma unroll
    for (int b=0; b<B; ++b) {
        float dot = warp_sum(acc[b])*sc[r];
        if (!(threadIdx.x%32)) y[b*rows+r] = activate ? act(dot) : dot;
    }
}
#define QD(B) extern "C" __global__ void qdense##B(const char4 *w, const float *s, const float4 *x, float *y, int m, int n, int a) { quant_dot<B>(w,s,x,y,m,n,a); }
QD(1)
QD(2)
QD(4)
QD(8)
QD(3)
QD(6)
QD(12)
QD(16)
extern "C" __global__ void wide_read(const float *s, const bf *logit, const bf *gain, float *out) {
    int b = blockIdx.x;
    s += b * 9216;
    float a = sigmoid(f32(logit[0])), c = sigmoid(f32(logit[1])), d = sigmoid(f32(logit[2]));
    float sum = 0.f, vals[12];
    #pragma unroll
    for (int j = 0; j < 12; ++j) {
        int i = j*256 + threadIdx.x;
        vals[j] = a*s[i] + c*s[3072+i] + d*s[6144+i];
        sum += vals[j]*vals[j];
    }
    float inv = rsqrtf(block_sum(sum)/3072 + 1e-5f);
    #pragma unroll
    for (int j = 0; j < 12; ++j) {
        int i = j*256 + threadIdx.x;
        out[b*3072+i] = vals[j]*inv*f32(gain[i]);
    }
}
extern "C" __global__ void wide_write(float *s, const bf *write, const bf *retain,
                                       const float *x, const float *extra, int add) {
    int i = blockIdx.x*blockDim.x + threadIdx.x, b = blockIdx.y, j = b*3072+i;
    float u = x[j] + (add ? extra[j] : 0.f);
    for (int r = 0; r < 3; ++r) {
        int k = (b*3+r)*3072+i;
        s[k] = (1.f - .1f*sigmoid(-f32(retain[r])))*s[k] + 2.f*sigmoid(f32(write[r]))*u;
    }
}
// One warp per row. E2M1 is low-nibble first; a scale covers 32 values.
__device__ float e2m1(unsigned v) {
    unsigned mag = v & 7;
    float a = mag < 2 ? .5f*mag : __uint_as_float((mag + 252u) << 22);
    return (v & 8) ? -a : a;
}
template<bool Pair> __device__ void expert_dot(const int *partners, const byte *w, const byte *sc, const int *ids,
                                   const float *x, float *out, int m, int n, int first) {
    // Interleave slots by output tile so shared experts can hit L2.
    int slot = blockIdx.y, r = (blockIdx.z*gridDim.x+blockIdx.x)*4 + threadIdx.x/32;
    int row = ids[slot]*m+r;
    int other = Pair ? partners[slot] : -1;
    if (other >= 0 && other < slot) return;
    const float *x2 = other < 0 ? x : x + (first ? other/10 : other)*n;
    float sum2 = 0.f;
    x += (first ? slot/10 : slot)*n;
    w += row*(n/2);
    sc += row*(n/32);
    float sum = 0.f;
    for (int j = (threadIdx.x%32)*8; j < n; j += 256) {
        unsigned v = *reinterpret_cast<const unsigned*>(w+j/2);
        float scale = __uint_as_float(unsigned(sc[j/32]) << 23), part = 0.f;
        float part2 = 0.f;
#ifndef NANO_SCALAR_FP4
        // PRMT selects four magnitudes at once, as exact half-unit integers.
        #pragma unroll
        for (int k = 0; k < 8; k += 4) {
            unsigned bits = v >> (4*k);
            unsigned mag = __byte_perm(0x03020100u, 0x0c080604u, bits & 0x7777);
            float4 in = *reinterpret_cast<const float4*>(x+j+k);
            float inputs[4] = {in.x, in.y, in.z, in.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float a = float((mag >> (8*i)) & 255) * .5f;
                unsigned sign = ((bits >> (4*i)) & 8u) << 28;
                float value = __uint_as_float(__float_as_uint(a) | sign);
                part += value*inputs[i];
                if (other >= 0) part2 += value*x2[j+k+i];
            }
        }
#else
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            part += e2m1(v >> (4*k))*x[j+k];
            if (other >= 0) part2 += e2m1(v >> (4*k))*x2[j+k];
        }
#endif
        sum += part*scale;
        if (other >= 0) sum2 += part2*scale;
    }
    if (other >= 0) {
        sum2 = warp_sum(sum2);
        if (!(threadIdx.x%32)) out[other*m+r] = first ? act(sum2) : sum2;
    }
    sum = warp_sum(sum);
    if (!(threadIdx.x%32)) out[slot*m+r] = first ? act(sum) : sum;
}
extern "C" __global__ void expert(const byte *w, const byte *sc, const int *ids,
        const float *x, float *out, int m, int n, int first) {
    expert_dot<false>(nullptr,w,sc,ids,x,out,m,n,first);
}
extern "C" __global__ void paired_expert(const byte *w, const byte *sc, const int *ids,
        const float *x, float *out, int m, int n, int first, const int *partners) {
    expert_dot<true>(partners,w,sc,ids,x,out,m,n,first);
}
extern "C" __global__ void pair_slots(const int *ids, int *partners) {
    int i=threadIdx.x, id=ids[i], rank=0, prev=-1, next=-1;
    for (int j=0;j<i;j++) if (ids[j]==id) { ++rank; prev=j; }
    for (int j=i+1;j<blockDim.x;j++) if (ids[j]==id) { next=j; break; }
    partners[i]=(rank&1)?prev:next;
}
extern "C" __global__ void mix(const float *experts, const float *weights, const bf *gain, float *y) {
    int b = blockIdx.x, t = threadIdx.x;
    float a = 0.f;
    for (int k = 0; k < 10; ++k) a += weights[b*10+k]*experts[(b*10+k)*768+t];
    y[b*768+t] = a*rsqrtf(block_sum(a*a)/768 + 1e-5f)*f32(gain[t]);
}
// Store unfiltered inputs in chronological order. Each 128-channel Q/K
// vector has its own L2 norm; the values are not normalized.
extern "C" __global__ void conv(float *x, const bf *w, float *history, int normalize) {
    int t = threadIdx.x, i = blockIdx.x*128+t, n = gridDim.x*128;
    int j = blockIdx.y*n+i;
    float *h = history+j*3;
    w += i*4;
    float v = h[0]*f32(w[0]) + h[1]*f32(w[1]) + h[2]*f32(w[2]) + x[j]*f32(w[3]);
    h[0] = h[1]; h[1] = h[2]; h[2] = x[j];
    v *= sigmoid(v);
    if (normalize) v *= rsqrtf(block_sum(v*v) + 1e-6f);
    x[j] = v;
}
// Each warp owns one value channel of a [64,128] state matrix. Decay once,
// apply all three delta updates in order, then query the new state.
extern "C" __global__ void gdp(const float *q, const float *k, const float *v,
                                const float *beta, const float *decay, const bf *A,
                                const bf *dt, float *state, const float *gate, float *out) {
    int h = blockIdx.y, d = blockIdx.x*4 + threadIdx.x/32, lane = threadIdx.x%32;
    int row = h*64+d;
    float z = decay[h]+f32(dt[h%24]);
    float forget = expf(-expf(f32(A[h%24]))*(fmaxf(z,0.f)+log1pf(expf(-fabsf(z)))));
    float s[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) s[j] = forget*state[row*128+j*32+lane];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        int u = h*3+i;
        float dot = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) dot += s[j]*k[u*128+j*32+lane];
        float delta = (v[u*64+d]-warp_sum(dot))*sigmoid(beta[u]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) s[j] += delta*k[u*128+j*32+lane];
    }
    float dot = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        state[row*128+j*32+lane] = s[j];
        dot += s[j]*q[h*128+j*32+lane];
    }
    dot = warp_sum(dot);
    if (!lane) out[row] = dot*rsqrtf(128.f)*gate[row]*sigmoid(gate[row]);
}
extern "C" __global__ void gated_norm(float *x, const bf *gain) {
    int i = blockIdx.x*64 + threadIdx.x;
    float a = x[i];
    x[i] = a*rsqrtf(block_sum(a*a)/64 + 1e-5f)*f32(gain[i%1536]);
}
extern "C" __global__ void append_rows(const float *k, const float *v, float *cache, const int *pos, int limit) {
    int b = blockIdx.x, t = threadIdx.x, i = (b*limit + pos[b])*512+t;
    cache[i] = k[b*256+t]; cache[i+256] = v[b*256+t];
}
// With <= 2048 tokens the DSA selection contains every causal position.
extern "C" __global__ void attend_rows(const float *q, const float *cache, const int *pos, int limit, float *out) {
    __shared__ float scores[2048];
    __shared__ float maxes[8];
    int t = threadIdx.x, h = blockIdx.x, n = pos[h/16]+1;
    cache += (h/16)*limit*512;
    q += h*256;
    for (int i = t/32; i < n; i += 8) {
        float dot = 0.f;
        for (int j = t%32; j < 256; j += 32) dot += q[j]*cache[i*512+j];
        dot = warp_sum(dot);
        if (!(t%32)) scores[i] = dot/16.f;
    }
    __syncthreads();
    float m = -3.40282346e38f;
    for (int i = t; i < n; i += 256) m = fmaxf(m,scores[i]);
    for (int d = 16; d; d >>= 1) m = fmaxf(m,__shfl_xor_sync(0xffffffff,m,d));
    if (!(t%32)) maxes[t/32] = m;
    __syncthreads();
    for (int j = 0; j < 8; ++j) m = fmaxf(m,maxes[j]);
    float sum = 0.f;
    for (int i = t; i < n; i += 256) sum += (scores[i] = expf(scores[i]-m));
    sum = block_sum(sum);
    float y = 0.f;
    for (int i = 0; i < n; ++i) y += scores[i]*cache[i*512+256+t];
    out[h*256+t] = y/sum;
}
extern "C" __global__ void advance(int *pos) { ++pos[threadIdx.x]; }

// Gather the last verified recurrent state independently for each sequence.
extern "C" __global__ void commit_rows(float *states, const int *accepted, int width) {
    int b=blockIdx.y, j=blockIdx.x*256+threadIdx.x, step=accepted[b];
    if (step && j<width) states[b*width+j]=states[(step*gridDim.y+b)*width+j];
}
// Soft mode: require top three (including ties at the cutoff conservatively)
// and a bounded gap. Never substitute EOS or other special tokens.
extern "C" __global__ void close_rank(const float *z, const int *ids, int *ok, float margin) {
    int i=blockIdx.x, t=threadIdx.x, id=ids[i];
    z+=i*262144;
    float val=z[id], m=val;
    int above=0;
    for(int j=t;j<262144;j+=256) {
        m=fmaxf(m,z[j]);
        above+=(z[j]>=val && j!=id);
    }
    __shared__ int reject;
    if(!t) reject=0;
    __syncthreads();
    if(m-val>margin) atomicExch(&reject,1);
    float count=block_sum(float(above));
    __syncthreads();
    if(!t) ok[i]=!reject && count<3;
}
extern "C" __global__ void copy_rows(const float *src, float *dst, int width) {
    int b=blockIdx.y, j=blockIdx.x*256+threadIdx.x;
    if (j<width) dst[b*width+j]=src[b*width+j];
}
extern "C" __global__ void rms_add(const float *x, const float *a, const float *b,
                                    const bf *gain, float *out, int adds, int stride) {
    int row=blockIdx.x, t=threadIdx.x;
    float val[12], sum=0;
    #pragma unroll
    for(int i=0;i<12;i++) {
        int j=row*3072+i*256+t;
        val[i]=x[j]+(adds ? a[j] : 0.f)+(adds>1 ? b[j] : 0.f);
        sum+=val[i]*val[i];
    }
    float inv=rsqrtf(block_sum(sum)/3072+1e-5f);
    for(int i=0;i<12;i++) out[row*stride+i*256+t]=val[i]*inv*f32(gain[i*256+t]);
}
extern "C" __global__ void add_res(float *x, const float *a) {
    int i=blockIdx.x*256+threadIdx.x; x[i]+=a[i];
}
// Blockwise activation quantization. One warp per 128 input columns.
extern "C" __global__ void pack_x(const float *x, signed char *q, float *scale) {
    int g=blockIdx.x*(blockDim.x/32)+threadIdx.x/32, t=threadIdx.x%32;
    float m=0;
    for(int j=0;j<4;j++) m=fmaxf(m,fabsf(x[g*128+t+j*32]));
    for(int d=16;d;d>>=1) m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,d));
    float s=m>0?m/127.f:1.f;
    if (!t) scale[g]=s;
    for(int j=0;j<4;j++) { int i=g*128+t+j*32; q[i]=__float2int_rn(x[i]/s); }
}
template<int B> __device__ void dots8(const int *w,const float *s,const int *x,const float *xs,float *y,int rows,int cols,int activate) {
    int r=blockIdx.x*4+threadIdx.x/32, lane=threadIdx.x%32;
    if(r>=rows) return;
    float acc[B]={};
    for(int g=0;g<cols/128;g++) {
        int a=w[r*(cols/4)+g*32+lane];
        #pragma unroll
        for(int b=0;b<B;b++) {
            int k=b*(cols/128)+g;
            acc[b]+=float(__dp4a(a,x[k*32+lane],0))*xs[k];
        }
    }
    #pragma unroll
    for(int b=0;b<B;b++) {
        float dot=warp_sum(acc[b])*s[r];
        if(!lane) y[b*rows+r]=activate?act(dot):dot;
    }
}
#define DOTS(B) extern "C" __global__ void dots##B(const int *w,const float *s,const int *x,const float *xs,float *y,int m,int n,int a){ dots8<B>(w,s,x,xs,y,m,n,a); }
DOTS(1)
DOTS(2)
DOTS(4)
DOTS(8)
DOTS(3)
DOTS(6)
DOTS(12)
DOTS(16)

// Symmetric groups of 64. Each byte holds two weights four columns apart.
extern "C" __global__ void pack4(const bf *w, byte *q, float *s) {
    int g=blockIdx.x*4+threadIdx.x/32, t=threadIdx.x%32;
    int j=g*64+(t/4)*8+t%4;
    float a=f32(w[j]), b=f32(w[j+4]), m=fmaxf(fabsf(a),fabsf(b));
    for(int d=16;d;d>>=1) m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,d));
    float scale=m>0?m/7.f:1.f;
    if(!t) s[g]=scale;
    q[g*32+t]=(__float2int_rn(a/scale)+8) | ((__float2int_rn(b/scale)+8)<<4);
}
template<int B> __device__ void nibble(const unsigned *w,const float *s,const int *x,const float *xs,float *y,int rows,int cols,int activate) {
    int r=blockIdx.x*4+threadIdx.x/32, lane=threadIdx.x%32;
    if(r>=rows) return;
    float acc[B]={};
    for(int j=lane;j<cols/8;j+=32) {
        int idx=r*(cols/8)+j;
        unsigned a=w[idx], lo=__vsub4(a&0x0f0f0f0f,0x08080808), hi=__vsub4((a>>4)&0x0f0f0f0f,0x08080808);
        float scale=s[idx/8];
        #pragma unroll
        for(int b=0;b<B;b++) {
            int k=b*(cols/8)+j;
            int v=__dp4a(int(lo),x[2*k],0);
            v=__dp4a(int(hi),x[2*k+1],v);
            acc[b]+=float(v)*(scale*xs[k/16]);
        }
    }
    #pragma unroll
    for(int b=0;b<B;b++) {
        float dot=warp_sum(acc[b]);
        if(!lane) y[b*rows+r]=activate?act(dot):dot;
    }
}
#define NIB(B) extern "C" __global__ void nib##B(const unsigned *w,const float *s,const int *x,const float *xs,float *y,int m,int n,int a){ nibble<B>(w,s,x,xs,y,m,n,a); }
NIB(1)
NIB(2)
NIB(4)
NIB(8)
NIB(3)
NIB(6)
NIB(12)
NIB(16)

// W3: four lanes jointly select a scale for one MX block. Channel
// importance is shared across experts within a layer and direction.
__device__ int code3(float v) { return max(-3,min(3,__float2int_rn(v))); }
extern "C" __global__ void fit3(const unsigned *src, const byte *scale, const float *importance,
        byte *q, bf *s, int n) {
    int i=blockIdx.x*128+threadIdx.x, count=gridDim.x*128;
    unsigned a=src[i];
    float best=3.40282346e38f, choice=1;
    for(int k=0;k<8;k++) {
        float step=.25f*(k+1), cost=0;
        #pragma unroll
        for(int j=0;j<8;j++) {
            float v=e2m1(a>>(4*j)), d=v-step*code3(v/step);
            cost+=importance[(i*8+j)%n]*d*d;
        }
        cost+=__shfl_xor_sync(0xffffffff,cost,1);
        cost+=__shfl_xor_sync(0xffffffff,cost,2);
        if(cost<best) { best=cost; choice=step; }
    }
    unsigned u=0;
    for(int j=0;j<8;j++) u|=unsigned(4+code3(e2m1(a>>(4*j))/choice))<<(3*(j/4)+6*(j%4));
    q[i]=u; q[i+count]=u>>8; q[i+2*count]=u>>16;
    if(!(i%4)) s[i/4]=__float_as_uint(choice*__uint_as_float(unsigned(scale[i/4])<<23))>>16;
}
// Stable rank sort for small fixed batches; visit matching tiles back to back.
extern "C" __global__ void slot_order(const int *ids, int *order) {
    int i=threadIdx.x, id=ids[i], rank=0;
    for (int j=0;j<blockDim.x;j++) rank+=(ids[j]<id || (ids[j]==id && j<i));
    order[rank]=i;
}
extern "C" __global__ void expert3(const byte *q, const bf *s, const int *ids, const int *x,
        float *out, int m, int n, int first, const float *xs, int count, const int *order, int sorted) {
    int slot=sorted ? order[blockIdx.y] : blockIdx.y;
    int r=(blockIdx.z*gridDim.x+blockIdx.x)*4+threadIdx.x/32;
    int row=ids[slot]*m+r, base=(first ? slot/10 : slot)*(n/8);
    float sum=0;
    for(int j=threadIdx.x%32;j<n/8;j+=32) {
        int i=row*(n/8)+j;
        unsigned u=q[i]|(unsigned(q[i+count])<<8)|(unsigned(q[i+2*count])<<16);
        unsigned v=(u&63)|((u&0xfc0)<<2)|((u&0x3f000)<<4)|((u&0xfc0000)<<6);
        int lo=__vsub4(v&0x07070707,0x04040404), hi=__vsub4((v>>3)&0x07070707,0x04040404);
        int k=base+j;
        int dot=__dp4a(hi,x[2*k+1],__dp4a(lo,x[2*k],0));
        sum+=float(dot)*(f32(s[i/4])*xs[k/16]);
    }
    sum=warp_sum(sum);
    if(!(threadIdx.x%32)) out[slot*m+r]=first?act(sum):sum;
}
