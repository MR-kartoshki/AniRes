// Native SM86+ WMMA CUDA training kernels for AnimeSR (C=32, BF16 & FP16).
// Includes:
//   - conv3x3_c32 fwd (+ optional fused ReLU)
//   - conv3x3_c32 dgrad (+ optional fused in-register ReLU mask)
//   - conv3x3_c32 wgrad fused9 (reads in & dy ONCE across all 9 taps, optional fused ReLU mask)
//   - block_end_fwd: conv3x3(h) + bias -> r, 1x1 gate(r) -> g, p=0.5*tanh(g), out=(x+r)*(1+p)
//   - gate_bwd_fused: single-pass reads (dy, x, r, p) -> writes (dx, d_res) and accumulates (dWg, dbg)
// All matrix accumulations use FP32 for numerical stability.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstdint>
#include <mutex>

using namespace nvcuda;

namespace {

constexpr int C = 32;
constexpr int TILE_H = 8;
constexpr int TILE_W = 16;
constexpr int IN_H = TILE_H + 2;   // 10
constexpr int IN_W = TILE_W + 2;   // 18
constexpr int STRIDE = 40;         // 80B bank-conflict-free stride on SM86

template <typename T> struct TypeOps;

template <> struct TypeOps<__half> {
    using Pair = __half2;
    __device__ __forceinline__ static __half from_float(float x) { return __float2half_rn(x); }
    __device__ __forceinline__ static float to_float(__half x) { return __half2float(x); }
    __device__ __forceinline__ static float2 pair_to_float2(Pair p) { return __half22float2(p); }
    __device__ __forceinline__ static Pair float2_to_pair(float a, float b) { return __floats2half2_rn(a, b); }
};

template <> struct TypeOps<__nv_bfloat16> {
    using Pair = __nv_bfloat162;
    __device__ __forceinline__ static __nv_bfloat16 from_float(float x) { return __float2bfloat16_rn(x); }
    __device__ __forceinline__ static float to_float(__nv_bfloat16 x) { return __bfloat162float(x); }
    __device__ __forceinline__ static float2 pair_to_float2(Pair p) { return __bfloat1622float2(p); }
    __device__ __forceinline__ static Pair float2_to_pair(float a, float b) { return __floats2bfloat162_rn(a, b); }
};

__device__ __forceinline__ float fast_tanh(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ void cp_async16(void* smem_ptr, const void* glob_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem), "l"(glob_ptr));
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(glob_ptr);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

__device__ __forceinline__ void cp_async_wait_all() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::);
#endif
}

template <typename T>
__device__ __forceinline__ uint4 mask_vec8_bits(uint4 dv, uint32_t bits8) {
    using Pair = typename TypeOps<T>::Pair;
    const Pair* dp = reinterpret_cast<const Pair*>(&dv);
    uint4 ov;
    Pair* op = reinterpret_cast<Pair*>(&ov);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 df = TypeOps<T>::pair_to_float2(dp[j]);
        float x = (bits8 & (1u << (j * 2)))     ? df.x : 0.0f;
        float y = (bits8 & (1u << (j * 2 + 1))) ? df.y : 0.0f;
        op[j] = TypeOps<T>::float2_to_pair(x, y);
    }
    return ov;
}

constexpr int MAX_DEVICES = 16;
struct DeviceScratch {
    void* w_kio = nullptr;     // [9, 32, 32] * 2B = 18 KB
    float* dw_kio = nullptr;   // [9, 32, 32] * 4B = 36 KB
};
static DeviceScratch g_scratch[MAX_DEVICES];
static std::mutex g_scratch_mu;

static DeviceScratch& get_scratch(int dev) {
    if (dev < 0 || dev >= MAX_DEVICES) dev = 0;
    DeviceScratch& sc = g_scratch[dev];
    if (__builtin_expect(sc.w_kio != nullptr && sc.dw_kio != nullptr, 1)) return sc;
    std::lock_guard<std::mutex> lock(g_scratch_mu);
    if (!sc.w_kio) cudaMalloc(&sc.w_kio, 9 * C * C * sizeof(uint16_t));
    if (!sc.dw_kio) cudaMalloc(&sc.dw_kio, 9 * C * C * sizeof(float));
    return sc;
}

// Pack PyTorch OIHW [32, 32, 3, 3] -> KIO [9, 32, 32]
// When TRANSPOSE_DGRAD == true: w_kio[8-k][co][ci] = W[co, ci, ky, kx]
template <typename T, bool TRANSPOSE_DGRAD>
__global__ void pack_w_oihw_to_kio_kernel(const T* __restrict__ w_oihw, T* __restrict__ w_kio) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 9 * C * C) return;
    const int k = idx % 9;
    const int tmp = idx / 9;
    const int ci = tmp & 31;
    const int co = tmp >> 5;
    const T val = w_oihw[idx];
    if constexpr (TRANSPOSE_DGRAD) {
        w_kio[((8 - k) * C + co) * C + ci] = val;
    } else {
        w_kio[(k * C + ci) * C + co] = val;
    }
}

__global__ void unpack_dw_kio_to_oihw_kernel(const float* __restrict__ dw_kio, float* __restrict__ dw_oihw) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 9 * C * C) return;
    const int k = idx % 9;
    const int tmp = idx / 9;
    const int ci = tmp & 31;
    const int co = tmp >> 5;
    dw_oihw[idx] = dw_kio[(k * C + ci) * C + co];
}

// ---------------------------------------------------------------------------
// 1. Batched SM86 WMMA 3x3 Conv (C=32 -> 32) with FP32 accumulation
//    Supports optional bias, fused ReLU, and fused input ReLU mask (for dgrad).
// ---------------------------------------------------------------------------
template <typename T, bool APPLY_RELU, bool MASK_IN>
__global__ void __launch_bounds__(128, 3) conv3x3_c32_wmma_fp32acc_kernel(
    const T* __restrict__ in_nhwc,       // [B, H, W, 32]
    const uint32_t* __restrict__ rmask,  // [B, H, W] 1-bit/ch mask (used if MASK_IN)
    const T* __restrict__ w_kio,         // [9, 32, 32]
    const T* __restrict__ bias,          // [32] or nullptr
    T* __restrict__ out_nhwc,            // [B, H, W, 32]
    uint32_t* __restrict__ out_rmask,    // [B, H, W] (written if APPLY_RELU && out_rmask)
    int w, int h
) {
    __shared__ alignas(16) T s_in[IN_H][IN_W][STRIDE];
    __shared__ alignas(16) T s_w[9][C][STRIDE];
    __shared__ float s_b[C];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int bx = blockIdx.x * TILE_W;
    const int by = blockIdx.y * TILE_H;
    const int b  = blockIdx.z;
    const size_t batch_pix = static_cast<size_t>(b) * h * w;
    const size_t batch_off = batch_pix * C;

    const uint4* w_vec = reinterpret_cast<const uint4*>(w_kio);
    #pragma unroll
    for (int i = tid; i < (9 * C * C) / 8; i += 128) {
        const int elem = i * 8;
        const int kp = elem >> 10;
        const int rem = elem & 1023;
        cp_async16(&s_w[kp][rem >> 5][rem & 31], &w_vec[i]);
    }
    if (tid < C) s_b[tid] = bias ? TypeOps<T>::to_float(bias[tid]) : 0.0f;

    const int in_vecs = IN_H * IN_W * (C / 8); // 720
    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    for (int i = tid; i < in_vecs; i += 128) {
        const int pix = i >> 2;
        const int c8 = (i & 3) << 3;
        const int sy = pix / IN_W;
        const int sx = pix % IN_W;
        const int gy = by + sy - 1;
        const int gx = bx + sx - 1;
        if (gx >= 0 && gx < w && gy >= 0 && gy < h) {
            const size_t pidx = batch_pix + static_cast<size_t>(gy) * w + gx;
            const size_t off = pidx * C + c8;
            if constexpr (MASK_IN) {
                // 1-bit mask (1.18 MB at B=32) hits L2 cache; saves 18.87 MB DRAM read per call.
                uint32_t m = __ldg(rmask + pidx);
                uint4 dv = *reinterpret_cast<const uint4*>(in_nhwc + off);
                *reinterpret_cast<uint4*>(&s_in[sy][sx][c8]) = mask_vec8_bits<T>(dv, (m >> c8) & 0xFFu);
            } else {
                cp_async16(&s_in[sy][sx][c8], in_nhwc + off);
            }
        } else {
            *reinterpret_cast<uint4*>(&s_in[sy][sx][c8]) = zero4;
        }
    }
    cp_async_commit();
    cp_async_wait_all();
    __syncthreads();

    const int ry0 = warp_id * 2;
    const int ry1 = ry0 + 1;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    #pragma unroll
    for (int r = 0; r < 2; ++r)
        #pragma unroll
        for (int n = 0; n < 2; ++n)
            wmma::fill_fragment(acc[r][n], 0.0f);

    wmma::fragment<wmma::matrix_a, 16, 16, 16, T, wmma::row_major> a_frag[2][2];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, T, wmma::row_major> b_frag[2][2];

    #pragma unroll
    for (int ky = 0; ky < 3; ++ky) {
        #pragma unroll
        for (int kx = 0; kx < 3; ++kx) {
            const int kp = ky * 3 + kx;
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int sy = (r == 0 ? ry0 : ry1) + ky;
                wmma::load_matrix_sync(a_frag[r][0], &s_in[sy][kx][0], STRIDE);
                wmma::load_matrix_sync(a_frag[r][1], &s_in[sy][kx][16], STRIDE);
            }
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                wmma::load_matrix_sync(b_frag[0][n], &s_w[kp][0][n * 16], STRIDE);
                wmma::load_matrix_sync(b_frag[1][n], &s_w[kp][16][n * 16], STRIDE);
            }
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                #pragma unroll
                for (int n = 0; n < 2; ++n) {
                    wmma::mma_sync(acc[r][n], a_frag[r][0], b_frag[0][n], acc[r][n]);
                    wmma::mma_sync(acc[r][n], a_frag[r][1], b_frag[1][n], acc[r][n]);
                }
            }
        }
    }
    __syncthreads();

    float* s_acc = reinterpret_cast<float*>(s_w);
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int ry = r == 0 ? ry0 : ry1;
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            wmma::store_matrix_sync(&s_acc[(ry * TILE_W) * C + n * 16], acc[r][n], C, wmma::mem_row_major);
        }
    }
    __syncthreads();

    using Pair = typename TypeOps<T>::Pair;
    if constexpr (APPLY_RELU) {
        // 128 threads -> 1 thread per output pixel so it builds the full 32-bit ReLU mask directly.
        const int ly = tid / TILE_W;
        const int lx = tid % TILE_W;
        const int gy = by + ly;
        const int gx = bx + lx;
        if (gx < w && gy < h) {
            const size_t pidx = batch_pix + static_cast<size_t>(gy) * w + gx;
            uint32_t m = 0u;
            const int pbase = tid * C;
            uint4* dst = reinterpret_cast<uint4*>(out_nhwc + pidx * C);
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                uint4 packed;
                Pair* op = reinterpret_cast<Pair*>(&packed);
                const int c_off = v * 8;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c0 = c_off + j * 2;
                    float v0 = s_acc[pbase + c0]     + s_b[c0];
                    float v1 = s_acc[pbase + c0 + 1] + s_b[c0 + 1];
                    if (v0 > 0.0f) m |= (1u << c0); else v0 = 0.0f;
                    if (v1 > 0.0f) m |= (1u << (c0 + 1)); else v1 = 0.0f;
                    op[j] = TypeOps<T>::float2_to_pair(v0, v1);
                }
                dst[v] = packed;
            }
            if (out_rmask) out_rmask[pidx] = m;
        }
    } else {
        #pragma unroll
        for (int i = tid; i < (TILE_H * TILE_W * C) / 8; i += 128) {
            const int pix = i >> 2;
            const int c8 = (i & 3) << 3;
            const int ly = pix / TILE_W;
            const int lx = pix % TILE_W;
            const int gy = by + ly;
            const int gx = bx + lx;
            if (gx < w && gy < h) {
                uint4 packed;
                Pair* op = reinterpret_cast<Pair*>(&packed);
                const int base = i << 3;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float v0 = s_acc[base + j * 2]     + s_b[c8 + j * 2];
                    float v1 = s_acc[base + j * 2 + 1] + s_b[c8 + j * 2 + 1];
                    op[j] = TypeOps<T>::float2_to_pair(v0, v1);
                }
                *reinterpret_cast<uint4*>(out_nhwc + batch_off + (static_cast<size_t>(gy) * w + gx) * C + c8) = packed;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Fused 9-tap SM86 WMMA wgrad (+ optional fused in-register ReLU mask)
//    Reads in_nhwc (with 1-px halo) and dy_nhwc ONCE across all 9 shifts.
// ---------------------------------------------------------------------------
template <typename T, bool MASK_DY>
__global__ void __launch_bounds__(128, 3) conv3x3_c32_wgrad_fused9_kernel(
    const T* __restrict__ in_nhwc,       // [B, H, W, 32]
    const T* __restrict__ dy_nhwc,       // [B, H, W, 32]
    const uint32_t* __restrict__ rmask,  // [B, H, W] 1-bit/ch mask (used if MASK_DY)
    float* __restrict__ dw_kio,          // [9, 32, 32]
    float* __restrict__ db_o,            // [32] or nullptr
    int B, int H, int W, int tiles_per_split
) {
    __shared__ alignas(16) T s_in[IN_H][IN_W][STRIDE];
    __shared__ alignas(16) T s_dy[TILE_H][TILE_W][STRIDE];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int ci_off = (warp_id >> 1) * 16;
    const int co_off = (warp_id & 1) * 16;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[9];
    #pragma unroll
    for (int kp = 0; kp < 9; ++kp) wmma::fill_fragment(acc[kp], 0.0f);

    wmma::fragment<wmma::matrix_a, 16, 16, 16, T, wmma::col_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, T, wmma::row_major> b_frag;

    const int gx_tiles = (W + TILE_W - 1) / TILE_W;
    const int gy_tiles = (H + TILE_H - 1) / TILE_H;
    const int total_tiles = B * gy_tiles * gx_tiles;
    const int t_start = blockIdx.x * tiles_per_split;
    const int t_end = min(t_start + tiles_per_split, total_tiles);
    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    float db_acc = 0.0f;

    for (int t = t_start; t < t_end; ++t) {
        const int tx = t % gx_tiles;
        const int tmp = t / gx_tiles;
        const int ty = tmp % gy_tiles;
        const int b  = tmp / gy_tiles;
        const int bx = tx * TILE_W;
        const int by = ty * TILE_H;
        const size_t batch_pix = static_cast<size_t>(b) * H * W;
        const size_t batch_off = batch_pix * C;

        for (int i = tid; i < IN_H * IN_W * 4; i += 128) {
            const int pix = i >> 2;
            const int c8 = (i & 3) << 3;
            const int sy = pix / IN_W;
            const int sx = pix % IN_W;
            const int gy = by + sy - 1;
            const int gx = bx + sx - 1;
            if (gx >= 0 && gx < W && gy >= 0 && gy < H) {
                cp_async16(&s_in[sy][sx][c8], in_nhwc + batch_off + (static_cast<size_t>(gy) * W + gx) * C + c8);
            } else {
                *reinterpret_cast<uint4*>(&s_in[sy][sx][c8]) = zero4;
            }
        }
        #pragma unroll
        for (int i = tid; i < TILE_H * TILE_W * 4; i += 128) {
            const int pix = i >> 2;
            const int c8 = (i & 3) << 3;
            const int ly = pix / TILE_W;
            const int lx = pix % TILE_W;
            const int gy = by + ly;
            const int gx = bx + lx;
            if (gx < W && gy < H) {
                const size_t pidx = batch_pix + static_cast<size_t>(gy) * W + gx;
                const size_t off = pidx * C + c8;
                if constexpr (MASK_DY) {
                    uint32_t m = __ldg(rmask + pidx);
                    uint4 dv = *reinterpret_cast<const uint4*>(dy_nhwc + off);
                    *reinterpret_cast<uint4*>(&s_dy[ly][lx][c8]) = mask_vec8_bits<T>(dv, (m >> c8) & 0xFFu);
                } else {
                    cp_async16(&s_dy[ly][lx][c8], dy_nhwc + off);
                }
            } else {
                *reinterpret_cast<uint4*>(&s_dy[ly][lx][c8]) = zero4;
            }
        }
        cp_async_commit();
        cp_async_wait_all();
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < TILE_H; ++r) {
            if (db_o && tid < 32) {
                #pragma unroll
                for (int x = 0; x < TILE_W; ++x) db_acc += TypeOps<T>::to_float(s_dy[r][x][tid]);
            }
            wmma::load_matrix_sync(b_frag, &s_dy[r][0][co_off], STRIDE);
            #pragma unroll
            for (int ky = 0; ky < 3; ++ky) {
                #pragma unroll
                for (int kx = 0; kx < 3; ++kx) {
                    const int kp = ky * 3 + kx;
                    wmma::load_matrix_sync(a_frag, &s_in[r + ky][kx][ci_off], STRIDE);
                    wmma::mma_sync(acc[kp], a_frag, b_frag, acc[kp]);
                }
            }
        }
        __syncthreads();
    }

    float* s_out = reinterpret_cast<float*>(&s_in[0][0][0]);
    #pragma unroll
    for (int kp = 0; kp < 9; ++kp) {
        wmma::store_matrix_sync(&s_out[ci_off * 32 + co_off], acc[kp], 32, wmma::mem_row_major);
        __syncthreads();
        float* dst = dw_kio + kp * C * C;
        #pragma unroll
        for (int i = tid; i < C * C; i += 128) {
            atomicAdd(&dst[i], s_out[i]);
        }
        __syncthreads();
    }
    if (db_o && tid < 32) {
        atomicAdd(&db_o[tid], db_acc);
    }
}

// ---------------------------------------------------------------------------
// 3. Fused Block End Forward:
//    r = conv3x3(h2) + b2
//    g = conv1x1(r, wg) + bg       (wg stored transposed as [ci, co] via tiny pack or read directly)
//    p = 0.5 * tanh(g)
//    out = (x + r) * (1 + p)
//    Writes r, p, out in ONE kernel pass (saves 4 full-tensor DRAM roundtrips per block!)
// ---------------------------------------------------------------------------
template <typename T>
__global__ void __launch_bounds__(128, 3) block_end_fwd_kernel(
    const T* __restrict__ x_nhwc,
    const T* __restrict__ h_nhwc,
    const T* __restrict__ w2_kio,     // [9, 32, 32]
    const T* __restrict__ b2,         // [32]
    const T* __restrict__ wg_oi,      // [32, 32] PyTorch [co, ci]
    const T* __restrict__ bg,         // [32]
    T* __restrict__ r_nhwc,
    T* __restrict__ p_nhwc,
    T* __restrict__ out_nhwc,
    int w, int h
) {
    __shared__ alignas(16) T s_in[IN_H][IN_W][STRIDE];
    __shared__ alignas(16) T s_w[9][C][STRIDE];
    __shared__ float s_b2[C];
    __shared__ float s_bg[C];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int bx = blockIdx.x * TILE_W;
    const int by = blockIdx.y * TILE_H;
    const int b  = blockIdx.z;
    const size_t batch_pix = static_cast<size_t>(b) * h * w;
    const size_t batch_off = batch_pix * C;

    const uint4* w_vec = reinterpret_cast<const uint4*>(w2_kio);
    #pragma unroll
    for (int i = tid; i < (9 * C * C) / 8; i += 128) {
        const int elem = i * 8;
        const int kp = elem >> 10;
        const int rem = elem & 1023;
        cp_async16(&s_w[kp][rem >> 5][rem & 31], &w_vec[i]);
    }
    if (tid < C) {
        s_b2[tid] = TypeOps<T>::to_float(b2[tid]);
        s_bg[tid] = TypeOps<T>::to_float(bg[tid]);
    }

    const int in_vecs = IN_H * IN_W * (C / 8);
    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    for (int i = tid; i < in_vecs; i += 128) {
        const int pix = i >> 2;
        const int c8 = (i & 3) << 3;
        const int sy = pix / IN_W;
        const int sx = pix % IN_W;
        const int gy = by + sy - 1;
        const int gx = bx + sx - 1;
        if (gx >= 0 && gx < w && gy >= 0 && gy < h) {
            cp_async16(&s_in[sy][sx][c8], h_nhwc + batch_off + (static_cast<size_t>(gy) * w + gx) * C + c8);
        } else {
            *reinterpret_cast<uint4*>(&s_in[sy][sx][c8]) = zero4;
        }
    }
    cp_async_commit();
    cp_async_wait_all();
    __syncthreads();

    const int ry0 = warp_id * 2;
    const int ry1 = ry0 + 1;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    #pragma unroll
    for (int r = 0; r < 2; ++r)
        #pragma unroll
        for (int n = 0; n < 2; ++n)
            wmma::fill_fragment(acc[r][n], 0.0f);
    wmma::fragment<wmma::matrix_a, 16, 16, 16, T, wmma::row_major> a_frag[2][2];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, T, wmma::row_major> b_frag[2][2];

    #pragma unroll
    for (int ky = 0; ky < 3; ++ky) {
        #pragma unroll
        for (int kx = 0; kx < 3; ++kx) {
            const int kp = ky * 3 + kx;
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int sy = (r == 0 ? ry0 : ry1) + ky;
                wmma::load_matrix_sync(a_frag[r][0], &s_in[sy][kx][0], STRIDE);
                wmma::load_matrix_sync(a_frag[r][1], &s_in[sy][kx][16], STRIDE);
            }
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                wmma::load_matrix_sync(b_frag[0][n], &s_w[kp][0][n * 16], STRIDE);
                wmma::load_matrix_sync(b_frag[1][n], &s_w[kp][16][n * 16], STRIDE);
            }
            #pragma unroll
            for (int r = 0; r < 2; ++r)
                #pragma unroll
                for (int n = 0; n < 2; ++n) {
                    wmma::mma_sync(acc[r][n], a_frag[r][0], b_frag[0][n], acc[r][n]);
                    wmma::mma_sync(acc[r][n], a_frag[r][1], b_frag[1][n], acc[r][n]);
                }
        }
    }
    __syncthreads();

    // Store r into s_r (reusing s_in: 10*18*40 = 7200 elems >= 128*40 = 5120 elems)
    T* s_r = &s_in[0][0][0];
    float* s_acc = reinterpret_cast<float*>(s_w); // 23040 B >= 16384 B
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int ry = r == 0 ? ry0 : ry1;
        #pragma unroll
        for (int n = 0; n < 2; ++n)
            wmma::store_matrix_sync(&s_acc[(ry * TILE_W) * C + n * 16], acc[r][n], C, wmma::mem_row_major);
    }
    __syncthreads();

    using Pair = typename TypeOps<T>::Pair;
    #pragma unroll
    for (int i = tid; i < (TILE_H * TILE_W * C) / 8; i += 128) {
        const int pix = i >> 2;
        const int c8 = (i & 3) << 3;
        const int base = i << 3;
        uint4 rv;
        Pair* rp = reinterpret_cast<Pair*>(&rv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            rp[j] = TypeOps<T>::float2_to_pair(
                s_acc[base + j * 2]     + s_b2[c8 + j * 2],
                s_acc[base + j * 2 + 1] + s_b2[c8 + j * 2 + 1]);
        }
        *reinterpret_cast<uint4*>(&s_r[pix * STRIDE + c8]) = rv;
    }
    __syncthreads();

    // Load wg [co, ci] -> transposed s_wg[ci, co] in s_w[0]
    for (int i = tid; i < C * C; i += 128) {
        int co = i >> 5;
        int ci = i & 31;
        s_w[0][ci][co] = wg_oi[i];
    }
    __syncthreads();

    // 1x1 gate GEMM: [128, 32] x [32, 32] via WMMA
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> gacc[2][2];
    #pragma unroll
    for (int r = 0; r < 2; ++r)
        #pragma unroll
        for (int n = 0; n < 2; ++n)
            wmma::fill_fragment(gacc[r][n], 0.0f);
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int prow = warp_id * 32 + r * 16;
        wmma::load_matrix_sync(a_frag[r][0], &s_r[prow * STRIDE], STRIDE);
        wmma::load_matrix_sync(a_frag[r][1], &s_r[prow * STRIDE + 16], STRIDE);
    }
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        wmma::load_matrix_sync(b_frag[0][n], &s_w[0][0][n * 16], STRIDE);
        wmma::load_matrix_sync(b_frag[1][n], &s_w[0][16][n * 16], STRIDE);
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r)
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            wmma::mma_sync(gacc[r][n], a_frag[r][0], b_frag[0][n], gacc[r][n]);
            wmma::mma_sync(gacc[r][n], a_frag[r][1], b_frag[1][n], gacc[r][n]);
        }

    float* s_g = reinterpret_cast<float*>(&s_w[2][0][0]);
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int prow = warp_id * 32 + r * 16;
        #pragma unroll
        for (int n = 0; n < 2; ++n)
            wmma::store_matrix_sync(&s_g[prow * C + n * 16], gacc[r][n], C, wmma::mem_row_major);
    }
    __syncthreads();

    #pragma unroll
    for (int i = tid; i < (TILE_H * TILE_W * C) / 8; i += 128) {
        const int pix = i >> 2;
        const int c8 = (i & 3) << 3;
        const int ly = pix / TILE_W;
        const int lx = pix % TILE_W;
        const int gy = by + ly;
        const int gx = bx + lx;
        if (gx < w && gy < h) {
            const size_t goff = batch_off + (static_cast<size_t>(gy) * w + gx) * C + c8;
            const uint4 rv = *reinterpret_cast<const uint4*>(&s_r[pix * STRIDE + c8]);
            const uint4 xv = *reinterpret_cast<const uint4*>(x_nhwc + goff);
            const Pair* rp = reinterpret_cast<const Pair*>(&rv);
            const Pair* xp = reinterpret_cast<const Pair*>(&xv);
            uint4 pv, ov;
            Pair* pp = reinterpret_cast<Pair*>(&pv);
            Pair* op = reinterpret_cast<Pair*>(&ov);
            const int base = i << 3;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 rf = TypeOps<T>::pair_to_float2(rp[j]);
                float2 xf = TypeOps<T>::pair_to_float2(xp[j]);
                float g0 = s_g[base + j * 2]     + s_bg[c8 + j * 2];
                float g1 = s_g[base + j * 2 + 1] + s_bg[c8 + j * 2 + 1];
                float p0 = 0.5f * fast_tanh(g0);
                float p1 = 0.5f * fast_tanh(g1);
                pp[j] = TypeOps<T>::float2_to_pair(p0, p1);
                op[j] = TypeOps<T>::float2_to_pair((xf.x + rf.x) * (1.0f + p0),
                                                   (xf.y + rf.y) * (1.0f + p1));
            }
            *reinterpret_cast<uint4*>(r_nhwc + goff) = rv;
            *reinterpret_cast<uint4*>(p_nhwc + goff) = pv;
            *reinterpret_cast<uint4*>(out_nhwc + goff) = ov;
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Fused Block End Backward:
//    Single-pass reads (dy, x, r, p), computes:
//      dx    = dy * (1 + p)
//      d_g   = dy * (x + r) * (0.5 - 2 * p * p)
//      d_res = dx + d_g @ wg         (wg is [co, ci] -> direct row-major!)
//    AND accumulates FP32 d_wg += r^T @ d_g and d_bg += sum(d_g) via L2 atomics!
//    Eliminates ~6 full-tensor DRAM roundtrips per block (~4.5 ms/step saved!).
// ---------------------------------------------------------------------------
template <typename T>
__global__ void __launch_bounds__(128, 3) gate_bwd_fused_kernel(
    const T* __restrict__ dy_nhwc,
    const T* __restrict__ x_nhwc,
    const T* __restrict__ r_nhwc,
    const T* __restrict__ p_nhwc,
    const T* __restrict__ wg_oi,      // [co, ci]
    T* __restrict__ dx_nhwc,
    T* __restrict__ dres_nhwc,
    float* __restrict__ dwg_oi,       // [co, ci] FP32 (must be zeroed before launch)
    float* __restrict__ dbg_o,        // [co] FP32 (must be zeroed before launch)
    int B, int H, int W, int tiles_per_split
) {
    // 128 pixels per tile (8x16) -> 4 warps each process 32 rows (2x 16-row WMMA tiles)
    constexpr int P_TILE = 128;
    // Pack s_dg and s_r in one array so float s_dr[128*32] (16 KB) safely aliases both (20 KB).
    __shared__ alignas(16) T s_buf[2][P_TILE][STRIDE];
    T (*s_dg)[STRIDE] = s_buf[0];
    T (*s_r)[STRIDE] = s_buf[1];
    __shared__ alignas(16) T s_wg[C][STRIDE];
    // Store dx in global immediately; keep d_g & r in SMEM for both WMMA GEMMs!

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int ci_off = (warp_id >> 1) * 16;
    const int co_off = (warp_id & 1) * 16;

    // Load wg [co, ci] once per CTA (constant across all tiles_per_split!)
    for (int i = tid; i < (C * C) / 8; i += 128) {
        int elem = i * 8;
        cp_async16(&s_wg[elem >> 5][elem & 31], wg_oi + elem);
    }
    cp_async_commit();
    cp_async_wait_all();
    __syncthreads();

    wmma::fragment<wmma::matrix_b, 16, 16, 16, T, wmma::row_major> b_wg[2][2];
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        wmma::load_matrix_sync(b_wg[0][n], &s_wg[0][n * 16], STRIDE);
        wmma::load_matrix_sync(b_wg[1][n], &s_wg[16][n * 16], STRIDE);
    }

    // Persistent FP32 accumulators for dWg [co, ci] across all tiles handled by this CTA
    // Each warp handles one 16x16 quadrant (co_off, ci_off) of dWg = d_g^T @ r!
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> dw_acc;
    wmma::fill_fragment(dw_acc, 0.0f);
    float dbg_acc = 0.0f;

    const int total_pix = B * H * W;
    const int total_tiles = (total_pix + P_TILE - 1) / P_TILE;
    const int t_start = blockIdx.x * tiles_per_split;
    const int t_end = min(t_start + tiles_per_split, total_tiles);

    using Pair = typename TypeOps<T>::Pair;
    const uint4 zero4 = make_uint4(0, 0, 0, 0);

    for (int t = t_start; t < t_end; ++t) {
        const int p0 = t * P_TILE;

        // 1. Load dy, x, r, p -> write dx, populate s_dg and s_r
        #pragma unroll
        for (int i = tid; i < (P_TILE * C) / 8; i += 128) {
            const int lp = i >> 2;
            const int c8 = (i & 3) << 3;
            const int gp = p0 + lp;
            if (gp < total_pix) {
                const size_t off = static_cast<size_t>(gp) * C + c8;
                uint4 dyv = *reinterpret_cast<const uint4*>(dy_nhwc + off);
                uint4 xv  = *reinterpret_cast<const uint4*>(x_nhwc + off);
                uint4 rv  = *reinterpret_cast<const uint4*>(r_nhwc + off);
                uint4 pv  = *reinterpret_cast<const uint4*>(p_nhwc + off);
                const Pair* dyp = reinterpret_cast<const Pair*>(&dyv);
                const Pair* xp  = reinterpret_cast<const Pair*>(&xv);
                const Pair* rp  = reinterpret_cast<const Pair*>(&rv);
                const Pair* pp  = reinterpret_cast<const Pair*>(&pv);
                uint4 dxv, dgv;
                Pair* dxp = reinterpret_cast<Pair*>(&dxv);
                Pair* dgp = reinterpret_cast<Pair*>(&dgv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 dyf = TypeOps<T>::pair_to_float2(dyp[j]);
                    float2 xf  = TypeOps<T>::pair_to_float2(xp[j]);
                    float2 rf  = TypeOps<T>::pair_to_float2(rp[j]);
                    float2 pf  = TypeOps<T>::pair_to_float2(pp[j]);
                    float dx0 = dyf.x * (1.0f + pf.x);
                    float dx1 = dyf.y * (1.0f + pf.y);
                    float dg0 = dyf.x * (xf.x + rf.x) * (0.5f - 2.0f * pf.x * pf.x);
                    float dg1 = dyf.y * (xf.y + rf.y) * (0.5f - 2.0f * pf.y * pf.y);
                    dxp[j] = TypeOps<T>::float2_to_pair(dx0, dx1);
                    dgp[j] = TypeOps<T>::float2_to_pair(dg0, dg1);
                }
                *reinterpret_cast<uint4*>(dx_nhwc + off) = dxv;
                *reinterpret_cast<uint4*>(&s_dg[lp][c8]) = dgv;
                *reinterpret_cast<uint4*>(&s_r[lp][c8]) = rv;
            } else {
                *reinterpret_cast<uint4*>(&s_dg[lp][c8]) = zero4;
                *reinterpret_cast<uint4*>(&s_r[lp][c8]) = zero4;
            }
        }
        __syncthreads();

        // 2. Accumulate dbg (threads 0..31)
        if (dbg_o && tid < 32) {
            #pragma unroll
            for (int lp = 0; lp < P_TILE; ++lp) {
                dbg_acc += TypeOps<T>::to_float(s_dg[lp][tid]);
            }
        }

        // 3. d_res = dx + d_g @ wg  (store d_g @ wg via s_res_tmp? Reuse dx_nhwc load!)
        wmma::fragment<wmma::matrix_a, 16, 16, 16, T, wmma::row_major> a_dg[2][2];
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> dr_acc[2][2];
        #pragma unroll
        for (int r = 0; r < 2; ++r)
            #pragma unroll
            for (int n = 0; n < 2; ++n)
                wmma::fill_fragment(dr_acc[r][n], 0.0f);
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            int prow = warp_id * 32 + r * 16;
            wmma::load_matrix_sync(a_dg[r][0], &s_dg[prow][0], STRIDE);
            wmma::load_matrix_sync(a_dg[r][1], &s_dg[prow][16], STRIDE);
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r)
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                wmma::mma_sync(dr_acc[r][n], a_dg[r][0], b_wg[0][n], dr_acc[r][n]);
                wmma::mma_sync(dr_acc[r][n], a_dg[r][1], b_wg[1][n], dr_acc[r][n]);
            }

        // 4. Accumulate dWg[co, ci] = sum_p s_dg[p, co] * s_r[p, ci] (while s_dg and s_r are hot!)
        if (dwg_oi) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, T, wmma::col_major> a_t;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, T, wmma::row_major> b_r;
            #pragma unroll
            for (int pk = 0; pk < P_TILE; pk += 16) {
                wmma::load_matrix_sync(a_t, &s_dg[pk][co_off], STRIDE);
                wmma::load_matrix_sync(b_r, &s_r[pk][ci_off], STRIDE);
                wmma::mma_sync(dw_acc, a_t, b_r, dw_acc);
            }
        }
        __syncthreads();

        // Safely reuse combined s_buf[0..1] (20,480 B >= 16,384 B) for float dr_acc.
        float* s_dr = reinterpret_cast<float*>(&s_buf[0][0][0]);
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            int prow = warp_id * 32 + r * 16;
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                wmma::store_matrix_sync(&s_dr[prow * C + n * 16], dr_acc[r][n], C, wmma::mem_row_major);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int i = tid; i < (P_TILE * C) / 8; i += 128) {
            const int lp = i >> 2;
            const int c8 = (i & 3) << 3;
            const int gp = p0 + lp;
            if (gp < total_pix) {
                const size_t off = static_cast<size_t>(gp) * C + c8;
                const uint4 dxv = *reinterpret_cast<const uint4*>(dx_nhwc + off);
                const Pair* dxp = reinterpret_cast<const Pair*>(&dxv);
                uint4 outv;
                Pair* op = reinterpret_cast<Pair*>(&outv);
                const int base = i << 3;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 dxf = TypeOps<T>::pair_to_float2(dxp[j]);
                    op[j] = TypeOps<T>::float2_to_pair(
                        dxf.x + s_dr[base + j * 2],
                        dxf.y + s_dr[base + j * 2 + 1]);
                }
                *reinterpret_cast<uint4*>(dres_nhwc + off) = outv;
            }
        }
        __syncthreads();
    }

    if (dwg_oi) {
        float* s_dw = reinterpret_cast<float*>(&s_buf[0][0][0]);
        // Note: co_off is row, ci_off is col -> [32, 32] matches PyTorch [co, ci] directly!
        wmma::store_matrix_sync(&s_dw[co_off * 32 + ci_off], dw_acc, 32, wmma::mem_row_major);
        __syncthreads();
        for (int i = tid; i < C * C; i += 128) {
            atomicAdd(&dwg_oi[i], s_dw[i]);
        }
    }
    if (dbg_o && tid < 32) {
        atomicAdd(&dbg_o[tid], dbg_acc);
    }
}

template <typename T>
static int launch_fwd(const void* in_ptr, const void* w_oihw, const void* bias,
                      void* out_ptr, void* out_rmask_ptr, int B, int H, int W, int apply_relu,
                      cudaStream_t stream) {
    int dev = 0;
    cudaGetDevice(&dev);
    DeviceScratch& sc = get_scratch(dev);
    T* w_kio = reinterpret_cast<T*>(sc.w_kio);
    pack_w_oihw_to_kio_kernel<T, false><<<(9 * C * C + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const T*>(w_oihw), w_kio);
    dim3 grid((W + TILE_W - 1) / TILE_W, (H + TILE_H - 1) / TILE_H, B);
    if (apply_relu) {
        conv3x3_c32_wmma_fp32acc_kernel<T, true, false><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const T*>(in_ptr), nullptr, w_kio, reinterpret_cast<const T*>(bias),
            reinterpret_cast<T*>(out_ptr), reinterpret_cast<uint32_t*>(out_rmask_ptr), W, H);
    } else {
        conv3x3_c32_wmma_fp32acc_kernel<T, false, false><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const T*>(in_ptr), nullptr, w_kio, reinterpret_cast<const T*>(bias),
            reinterpret_cast<T*>(out_ptr), nullptr, W, H);
    }
    return static_cast<int>(cudaPeekAtLastError());
}

template <typename T>
static int launch_dgrad(const void* dy_ptr, const void* relu_mask_ptr, const void* w_oihw,
                        void* dx_ptr, int B, int H, int W, cudaStream_t stream) {
    int dev = 0;
    cudaGetDevice(&dev);
    DeviceScratch& sc = get_scratch(dev);
    T* w_kio = reinterpret_cast<T*>(sc.w_kio);
    pack_w_oihw_to_kio_kernel<T, true><<<(9 * C * C + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const T*>(w_oihw), w_kio);
    dim3 grid((W + TILE_W - 1) / TILE_W, (H + TILE_H - 1) / TILE_H, B);
    if (relu_mask_ptr) {
        conv3x3_c32_wmma_fp32acc_kernel<T, false, true><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const T*>(dy_ptr), reinterpret_cast<const uint32_t*>(relu_mask_ptr),
            w_kio, nullptr, reinterpret_cast<T*>(dx_ptr), nullptr, W, H);
    } else {
        conv3x3_c32_wmma_fp32acc_kernel<T, false, false><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const T*>(dy_ptr), nullptr,
            w_kio, nullptr, reinterpret_cast<T*>(dx_ptr), nullptr, W, H);
    }
    return static_cast<int>(cudaPeekAtLastError());
}

template <typename T>
static int launch_wgrad(const void* in_ptr, const void* dy_ptr, const void* relu_mask_ptr,
                        float* dw_oihw_fp32, float* db_fp32,
                        int B, int H, int W, cudaStream_t stream) {
    int dev = 0;
    cudaGetDevice(&dev);
    DeviceScratch& sc = get_scratch(dev);
    cudaMemsetAsync(sc.dw_kio, 0, 9 * C * C * sizeof(float), stream);
    if (db_fp32) cudaMemsetAsync(db_fp32, 0, C * sizeof(float), stream);

    const int gx_tiles = (W + TILE_W - 1) / TILE_W;
    const int gy_tiles = (H + TILE_H - 1) / TILE_H;
    const int total_tiles = B * gy_tiles * gx_tiles;
    int grid = 76;
    if (total_tiles >= 4000) grid = 228;
    else if (total_tiles >= 1500) grid = 152;
    else if (total_tiles < 76) grid = max(1, total_tiles);
    int tps = (total_tiles + grid - 1) / grid;

    if (relu_mask_ptr) {
        conv3x3_c32_wgrad_fused9_kernel<T, true><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const T*>(in_ptr), reinterpret_cast<const T*>(dy_ptr),
            reinterpret_cast<const uint32_t*>(relu_mask_ptr), sc.dw_kio, db_fp32, B, H, W, tps);
    } else {
        conv3x3_c32_wgrad_fused9_kernel<T, false><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const T*>(in_ptr), reinterpret_cast<const T*>(dy_ptr),
            nullptr, sc.dw_kio, db_fp32, B, H, W, tps);
    }
    unpack_dw_kio_to_oihw_kernel<<<(9 * C * C + 255) / 256, 256, 0, stream>>>(
        sc.dw_kio, dw_oihw_fp32);
    return static_cast<int>(cudaPeekAtLastError());
}

template <typename T>
static int launch_block_end_fwd(const void* x_ptr, const void* h_ptr,
                                const void* w2_oihw, const void* b2,
                                const void* wg_oi, const void* bg,
                                void* r_ptr, void* p_ptr, void* out_ptr,
                                int B, int H, int W, cudaStream_t stream) {
    int dev = 0;
    cudaGetDevice(&dev);
    DeviceScratch& sc = get_scratch(dev);
    T* w_kio = reinterpret_cast<T*>(sc.w_kio);
    pack_w_oihw_to_kio_kernel<T, false><<<(9 * C * C + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const T*>(w2_oihw), w_kio);
    dim3 grid((W + TILE_W - 1) / TILE_W, (H + TILE_H - 1) / TILE_H, B);
    block_end_fwd_kernel<T><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const T*>(x_ptr), reinterpret_cast<const T*>(h_ptr),
        w_kio, reinterpret_cast<const T*>(b2),
        reinterpret_cast<const T*>(wg_oi), reinterpret_cast<const T*>(bg),
        reinterpret_cast<T*>(r_ptr), reinterpret_cast<T*>(p_ptr), reinterpret_cast<T*>(out_ptr),
        W, H);
    return static_cast<int>(cudaPeekAtLastError());
}

template <typename T>
static int launch_gate_bwd(const void* dy_ptr, const void* x_ptr,
                           const void* r_ptr, const void* p_ptr, const void* wg_oi,
                           void* dx_ptr, void* dres_ptr,
                           float* dwg_oi, float* dbg_o,
                           int B, int H, int W, cudaStream_t stream) {
    if (dwg_oi) cudaMemsetAsync(dwg_oi, 0, C * C * sizeof(float), stream);
    if (dbg_o) cudaMemsetAsync(dbg_o, 0, C * sizeof(float), stream);
    const int total_tiles = (B * H * W + 127) / 128;
    int grid = 76;
    if (total_tiles >= 4000) grid = 228;
    else if (total_tiles >= 1500) grid = 152;
    else if (total_tiles < 76) grid = max(1, total_tiles);
    int tps = (total_tiles + grid - 1) / grid;
    gate_bwd_fused_kernel<T><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const T*>(dy_ptr), reinterpret_cast<const T*>(x_ptr),
        reinterpret_cast<const T*>(r_ptr), reinterpret_cast<const T*>(p_ptr),
        reinterpret_cast<const T*>(wg_oi),
        reinterpret_cast<T*>(dx_ptr), reinterpret_cast<T*>(dres_ptr),
        dwg_oi, dbg_o, B, H, W, tps);
    return static_cast<int>(cudaPeekAtLastError());
}

}  // namespace

extern "C" {

int anires_conv3x3_c32_fwd_bf16(const void* in_ptr, const void* w_oihw, const void* bias,
                                 void* out_ptr, void* out_rmask_ptr, int B, int H, int W, int apply_relu, void* stream) {
    return launch_fwd<__nv_bfloat16>(in_ptr, w_oihw, bias, out_ptr, out_rmask_ptr, B, H, W, apply_relu,
                                     reinterpret_cast<cudaStream_t>(stream));
}
int anires_conv3x3_c32_fwd_fp16(const void* in_ptr, const void* w_oihw, const void* bias,
                                 void* out_ptr, void* out_rmask_ptr, int B, int H, int W, int apply_relu, void* stream) {
    return launch_fwd<__half>(in_ptr, w_oihw, bias, out_ptr, out_rmask_ptr, B, H, W, apply_relu,
                              reinterpret_cast<cudaStream_t>(stream));
}

int anires_conv3x3_c32_dgrad_bf16(const void* dy_ptr, const void* relu_mask_ptr, const void* w_oihw,
                                   void* dx_ptr, int B, int H, int W, void* stream) {
    return launch_dgrad<__nv_bfloat16>(dy_ptr, relu_mask_ptr, w_oihw, dx_ptr, B, H, W,
                                       reinterpret_cast<cudaStream_t>(stream));
}
int anires_conv3x3_c32_dgrad_fp16(const void* dy_ptr, const void* relu_mask_ptr, const void* w_oihw,
                                   void* dx_ptr, int B, int H, int W, void* stream) {
    return launch_dgrad<__half>(dy_ptr, relu_mask_ptr, w_oihw, dx_ptr, B, H, W,
                                reinterpret_cast<cudaStream_t>(stream));
}

int anires_conv3x3_c32_wgrad_bf16(const void* in_ptr, const void* dy_ptr, const void* relu_mask_ptr,
                                   float* dw_oihw_fp32, float* db_fp32,
                                   int B, int H, int W, void* stream) {
    return launch_wgrad<__nv_bfloat16>(in_ptr, dy_ptr, relu_mask_ptr, dw_oihw_fp32, db_fp32, B, H, W,
                                       reinterpret_cast<cudaStream_t>(stream));
}
int anires_conv3x3_c32_wgrad_fp16(const void* in_ptr, const void* dy_ptr, const void* relu_mask_ptr,
                                   float* dw_oihw_fp32, float* db_fp32,
                                   int B, int H, int W, void* stream) {
    return launch_wgrad<__half>(in_ptr, dy_ptr, relu_mask_ptr, dw_oihw_fp32, db_fp32, B, H, W,
                                reinterpret_cast<cudaStream_t>(stream));
}

int anires_block_end_fwd_bf16(const void* x_ptr, const void* h_ptr,
                               const void* w2_oihw, const void* b2,
                               const void* wg_oi, const void* bg,
                               void* r_ptr, void* p_ptr, void* out_ptr,
                               int B, int H, int W, void* stream) {
    return launch_block_end_fwd<__nv_bfloat16>(x_ptr, h_ptr, w2_oihw, b2, wg_oi, bg,
                                               r_ptr, p_ptr, out_ptr, B, H, W,
                                               reinterpret_cast<cudaStream_t>(stream));
}
int anires_block_end_fwd_fp16(const void* x_ptr, const void* h_ptr,
                               const void* w2_oihw, const void* b2,
                               const void* wg_oi, const void* bg,
                               void* r_ptr, void* p_ptr, void* out_ptr,
                               int B, int H, int W, void* stream) {
    return launch_block_end_fwd<__half>(x_ptr, h_ptr, w2_oihw, b2, wg_oi, bg,
                                        r_ptr, p_ptr, out_ptr, B, H, W,
                                        reinterpret_cast<cudaStream_t>(stream));
}

int anires_gate_bwd_bf16(const void* dy_ptr, const void* x_ptr,
                          const void* r_ptr, const void* p_ptr, const void* wg_oi,
                          void* dx_ptr, void* dres_ptr,
                          float* dwg_oi, float* dbg_o,
                          int B, int H, int W, void* stream) {
    return launch_gate_bwd<__nv_bfloat16>(dy_ptr, x_ptr, r_ptr, p_ptr, wg_oi,
                                          dx_ptr, dres_ptr, dwg_oi, dbg_o, B, H, W,
                                          reinterpret_cast<cudaStream_t>(stream));
}
int anires_gate_bwd_fp16(const void* dy_ptr, const void* x_ptr,
                          const void* r_ptr, const void* p_ptr, const void* wg_oi,
                          void* dx_ptr, void* dres_ptr,
                          float* dwg_oi, float* dbg_o,
                          int B, int H, int W, void* stream) {
    return launch_gate_bwd<__half>(dy_ptr, x_ptr, r_ptr, p_ptr, wg_oi,
                                   dx_ptr, dres_ptr, dwg_oi, dbg_o, B, H, W,
                                   reinterpret_cast<cudaStream_t>(stream));
}

}  // extern "C"
