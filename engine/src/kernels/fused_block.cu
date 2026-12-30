#include "kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <mma.h>

using namespace nvcuda;

namespace anires {

namespace {

constexpr int C = 32;
constexpr int TILE_H = 8;
constexpr int TILE_W = 16;
constexpr int IN_H = TILE_H + 2;   // 10
constexpr int IN_W = TILE_W + 2;   // 18
constexpr int IN_STRIDE = 40;      // 80B bank-conflict-free!
constexpr int W_STRIDE = 40;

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
    *reinterpret_cast<uint4*>(smem_ptr) = __ldg(reinterpret_cast<const uint4*>(glob_ptr));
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

// 2D L2-cache-friendly vertical stripe swizzling.
// When swizzle_log2 == 0, uses standard 2D grid (blockIdx.x, blockIdx.y).
// When swizzle_log2 > 0, uses 1D grid of length grid_x * grid_y grouped into
// vertical stripes of width SW = 1 << swizzle_log2 so overlapping tile halos stay hot in L2.
__device__ __forceinline__ bool swizzle_cta_2d(
    int grid_x, int grid_y, int swizzle_log2, int& tile_x, int& tile_y
) {
    if (swizzle_log2 <= 0) {
        tile_x = static_cast<int>(blockIdx.x);
        tile_y = static_cast<int>(blockIdx.y);
        return (tile_x < grid_x && tile_y < grid_y);
    }
    const int linear = static_cast<int>(blockIdx.x);
    const int sw = 1 << swizzle_log2;
    const int group_blocks = sw * grid_y;
    const int group_id = linear / group_blocks;
    const int in_group = linear - group_id * group_blocks;
    const int x_base = group_id * sw;
    const int cur_sw = min(sw, grid_x - x_base);
    tile_y = in_group / cur_sw;
    tile_x = x_base + (in_group - tile_y * cur_sw);
    return (tile_x < grid_x && tile_y < grid_y);
}

// ===========================================================================
// Variant 1: Turing (sm_75) Low-SMEM High-Occupancy Kernels (<= 22.7 KB/CTA)
// Fits 2 CTAs/SM on Turing's 64 KB SMEM/SM (vs 1 CTA/SM with v5's 37.6 KB).
// Also runs on Ampere/Ada/Blackwell for cross-variant parity testing.
// ===========================================================================
__global__ void __launch_bounds__(128, 2) conv3x3_c32_relu_turing_kernel(
    const __half* __restrict__ in_nhwc,
    const __half* __restrict__ w_kio,   // [9, 32, 32]
    const __half* __restrict__ bias,    // [32]
    __half* __restrict__ out_nhwc,
    int w, int h, int grid_x, int grid_y, int swizzle_log2
) {
    int tile_x, tile_y;
    if (!swizzle_cta_2d(grid_x, grid_y, swizzle_log2, tile_x, tile_y)) return;

    __shared__ alignas(16) __half s_in[IN_H][IN_W][IN_STRIDE];
    __shared__ union {
        alignas(16) __half w[C][W_STRIDE];            // 2,560 B
        alignas(16) __half acc[TILE_H * TILE_W * C];  // 8,192 B
    } s_work;
    __shared__ __half s_b[C];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int bx = tile_x * TILE_W;
    const int by = tile_y * TILE_H;

    if (tid < C) s_b[tid] = bias[tid];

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
            *reinterpret_cast<uint4*>(&s_in[sy][sx][c8]) =
                __ldg(reinterpret_cast<const uint4*>(in_nhwc + (static_cast<size_t>(gy) * w + gx) * C + c8));
        } else {
            *reinterpret_cast<uint4*>(&s_in[sy][sx][c8]) = zero4;
        }
    }
    __syncthreads();

    const int ry0 = warp_id * 2;
    const int ry1 = ry0 + 1;

    wmma::fragment<wmma::accumulator, 16, 16, 16, __half> acc[2][2];
    #pragma unroll
    for (int r = 0; r < 2; ++r)
        #pragma unroll
        for (int n = 0; n < 2; ++n)
            wmma::fill_fragment(acc[r][n], __float2half(0.0f));

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag[2][2];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag[2][2];

    for (int ky = 0; ky < 3; ++ky) {
        for (int kx = 0; kx < 3; ++kx) {
            const int kp = ky * 3 + kx;
            const uint4* w_vec = reinterpret_cast<const uint4*>(w_kio + kp * C * C);
            const int ci = tid;  // 128 threads load 128 uint4 = 32*32 halves (1 vec per thread!)
            const int elem = ci * 8;
            *reinterpret_cast<uint4*>(&s_work.w[elem >> 5][elem & 31]) = __ldg(&w_vec[ci]);
            __syncthreads();

            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int sy = (r == 0 ? ry0 : ry1) + ky;
                wmma::load_matrix_sync(a_frag[r][0], &s_in[sy][kx][0], IN_STRIDE);
                wmma::load_matrix_sync(a_frag[r][1], &s_in[sy][kx][16], IN_STRIDE);
            }
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                wmma::load_matrix_sync(b_frag[0][n], &s_work.w[0][n * 16], W_STRIDE);
                wmma::load_matrix_sync(b_frag[1][n], &s_work.w[16][n * 16], W_STRIDE);
            }
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                #pragma unroll
                for (int n = 0; n < 2; ++n) {
                    wmma::mma_sync(acc[r][n], a_frag[r][0], b_frag[0][n], acc[r][n]);
                    wmma::mma_sync(acc[r][n], a_frag[r][1], b_frag[1][n], acc[r][n]);
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int ry = (r == 0 ? ry0 : ry1);
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            wmma::store_matrix_sync(&s_work.acc[(ry * TILE_W) * C + n * 16], acc[r][n], C, wmma::mem_row_major);
        }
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
            const uint4 av = *reinterpret_cast<const uint4*>(s_work.acc + (i << 3));
            const __half2* ah2 = reinterpret_cast<const __half2*>(&av);
            const __half2* bh2 = reinterpret_cast<const __half2*>(&s_b[c8]);
            const __half2 zero2 = __float2half2_rn(0.0f);
            uint4 packed;
            __half2* oh2 = reinterpret_cast<__half2*>(&packed);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                oh2[j] = __hmax2(__hadd2(ah2[j], bh2[j]), zero2);
            }
            *reinterpret_cast<uint4*>(out_nhwc + (static_cast<size_t>(gy) * w + gx) * C + c8) = packed;
        }
    }
}

template <int GATE_KIND>
__global__ void __launch_bounds__(128, 2) conv3x3_c32_res_gate_turing_kernel(
    const __half* __restrict__ x_nhwc,
    const __half* __restrict__ h_nhwc,
    const __half* __restrict__ w2_kio,
    const __half* __restrict__ b2,
    const __half* __restrict__ wg_io,
    const __half* __restrict__ bg,
    __half* __restrict__ out_nhwc,
    int w, int h, int grid_x, int grid_y, int swizzle_log2
) {
    int tile_x, tile_y;
    if (!swizzle_cta_2d(grid_x, grid_y, swizzle_log2, tile_x, tile_y)) return;

    __shared__ alignas(16) __half s_in[IN_H][IN_W][IN_STRIDE];
    __shared__ union {
        alignas(16) __half w[C][W_STRIDE];
        alignas(16) __half acc[TILE_H * TILE_W * C];
    } s_work;
    __shared__ __half s_b2[C];
    __shared__ __half s_bg[C];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int bx = tile_x * TILE_W;
    const int by = tile_y * TILE_H;

    if (tid < C) {
        s_b2[tid] = b2[tid];
        if constexpr (GATE_KIND != 0) s_bg[tid] = bg[tid];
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
            *reinterpret_cast<uint4*>(&s_in[sy][sx][c8]) =
                __ldg(reinterpret_cast<const uint4*>(h_nhwc + (static_cast<size_t>(gy) * w + gx) * C + c8));
        } else {
            *reinterpret_cast<uint4*>(&s_in[sy][sx][c8]) = zero4;
        }
    }
    __syncthreads();

    const int ry0 = warp_id * 2;
    const int ry1 = ry0 + 1;

    wmma::fragment<wmma::accumulator, 16, 16, 16, __half> acc[2][2];
    #pragma unroll
    for (int r = 0; r < 2; ++r)
        #pragma unroll
        for (int n = 0; n < 2; ++n)
            wmma::fill_fragment(acc[r][n], __float2half(0.0f));

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag[2][2];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag[2][2];

    for (int ky = 0; ky < 3; ++ky) {
        for (int kx = 0; kx < 3; ++kx) {
            const int kp = ky * 3 + kx;
            const uint4* w_vec = reinterpret_cast<const uint4*>(w2_kio + kp * C * C);
            const int elem = tid * 8;
            *reinterpret_cast<uint4*>(&s_work.w[elem >> 5][elem & 31]) = __ldg(&w_vec[tid]);
            __syncthreads();

            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int sy = (r == 0 ? ry0 : ry1) + ky;
                wmma::load_matrix_sync(a_frag[r][0], &s_in[sy][kx][0], IN_STRIDE);
                wmma::load_matrix_sync(a_frag[r][1], &s_in[sy][kx][16], IN_STRIDE);
            }
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                wmma::load_matrix_sync(b_frag[0][n], &s_work.w[0][n * 16], W_STRIDE);
                wmma::load_matrix_sync(b_frag[1][n], &s_work.w[16][n * 16], W_STRIDE);
            }
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                #pragma unroll
                for (int n = 0; n < 2; ++n) {
                    wmma::mma_sync(acc[r][n], a_frag[r][0], b_frag[0][n], acc[r][n]);
                    wmma::mma_sync(acc[r][n], a_frag[r][1], b_frag[1][n], acc[r][n]);
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int ry = (r == 0 ? ry0 : ry1);
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            wmma::store_matrix_sync(&s_work.acc[(ry * TILE_W) * C + n * 16], acc[r][n], C, wmma::mem_row_major);
        }
    }
    __syncthreads();

    if constexpr (GATE_KIND == 0) {
        #pragma unroll
        for (int i = tid; i < (TILE_H * TILE_W * C) / 8; i += 128) {
            const int pix = i >> 2;
            const int c8 = (i & 3) << 3;
            const int ly = pix / TILE_W;
            const int lx = pix % TILE_W;
            const int gy = by + ly;
            const int gx = bx + lx;
            if (gx < w && gy < h) {
                const size_t offset = (static_cast<size_t>(gy) * w + gx) * C + c8;
                const uint4 xv = *reinterpret_cast<const uint4*>(x_nhwc + offset);
                const uint4 rv = *reinterpret_cast<const uint4*>(s_work.acc + (i << 3));
                const __half2* xh = reinterpret_cast<const __half2*>(&xv);
                const __half2* rh = reinterpret_cast<const __half2*>(&rv);
                const __half2* bh = reinterpret_cast<const __half2*>(&s_b2[c8]);
                uint4 packed;
                __half2* oh = reinterpret_cast<__half2*>(&packed);
                #pragma unroll
                for (int j = 0; j < 4; ++j) oh[j] = __hadd2(xh[j], __hadd2(rh[j], bh[j]));
                *reinterpret_cast<uint4*>(out_nhwc + offset) = packed;
            }
        }
    } else {
        #pragma unroll
        for (int i = tid; i < (TILE_H * TILE_W * C) / 8; i += 128) {
            const int pix = i >> 2;
            const int c8 = (i & 3) << 3;
            const int ly = pix / TILE_W;
            const int lx = pix % TILE_W;
            const uint4 rv = *reinterpret_cast<const uint4*>(s_work.acc + (i << 3));
            const __half2* rh = reinterpret_cast<const __half2*>(&rv);
            const __half2* bh = reinterpret_cast<const __half2*>(&s_b2[c8]);
            uint4 packed;
            __half2* oh = reinterpret_cast<__half2*>(&packed);
            #pragma unroll
            for (int j = 0; j < 4; ++j) oh[j] = __hadd2(rh[j], bh[j]);
            *reinterpret_cast<uint4*>(&s_in[ly][lx][c8]) = packed;
        }
        __syncthreads();

        const uint4* wg_vec = reinterpret_cast<const uint4*>(wg_io);
        const int elem = tid * 8;
        *reinterpret_cast<uint4*>(&s_work.w[elem >> 5][elem & 31]) = __ldg(&wg_vec[tid]);
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, __half> gacc[2][2];
        #pragma unroll
        for (int r = 0; r < 2; ++r)
            #pragma unroll
            for (int n = 0; n < 2; ++n)
                wmma::fill_fragment(gacc[r][n], __float2half(0.0f));

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> ga[2][2];
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> gb[2][2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int sy = (r == 0 ? ry0 : ry1);
            wmma::load_matrix_sync(ga[r][0], &s_in[sy][0][0], IN_STRIDE);
            wmma::load_matrix_sync(ga[r][1], &s_in[sy][0][16], IN_STRIDE);
        }
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            wmma::load_matrix_sync(gb[0][n], &s_work.w[0][n * 16], W_STRIDE);
            wmma::load_matrix_sync(gb[1][n], &s_work.w[16][n * 16], W_STRIDE);
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                wmma::mma_sync(gacc[r][n], ga[r][0], gb[0][n], gacc[r][n]);
                wmma::mma_sync(gacc[r][n], ga[r][1], gb[1][n], gacc[r][n]);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int ry = (r == 0 ? ry0 : ry1);
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                wmma::store_matrix_sync(&s_work.acc[(ry * TILE_W) * C + n * 16], gacc[r][n], C, wmma::mem_row_major);
            }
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
                const size_t offset = (static_cast<size_t>(gy) * w + gx) * C + c8;
                const uint4 xv = *reinterpret_cast<const uint4*>(x_nhwc + offset);
                const uint4 rv = *reinterpret_cast<const uint4*>(&s_in[ly][lx][c8]);
                const uint4 gv = *reinterpret_cast<const uint4*>(s_work.acc + (i << 3));
                const __half2* xh = reinterpret_cast<const __half2*>(&xv);
                const __half2* rh = reinterpret_cast<const __half2*>(&rv);
                const __half2* gh = reinterpret_cast<const __half2*>(&gv);
                const __half2* bh = reinterpret_cast<const __half2*>(&s_bg[c8]);
                uint4 packed;
                __half2* oh = reinterpret_cast<__half2*>(&packed);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __half22float2(xh[j]);
                    float2 rf = __half22float2(rh[j]);
                    float2 gf = __half22float2(gh[j]);
                    float2 bf = __half22float2(bh[j]);
                    float p0 = gf.x + bf.x;
                    float p1 = gf.y + bf.y;
                    if constexpr (GATE_KIND == 2) {
                        p0 = 0.5f * fast_tanh(p0);
                        p1 = 0.5f * fast_tanh(p1);
                    }
                    oh[j] = __floats2half2_rn((xf.x + rf.x) * (1.0f + p0),
                                              (xf.y + rf.y) * (1.0f + p1));
                }
                *reinterpret_cast<uint4*>(out_nhwc + offset) = packed;
            }
        }
    }
}

// ===========================================================================
// Variant 2: Baseline SM86 FP16 Tensor Core WMMA v5 (37.6 KB/CTA)
// Preserved intact for A/B comparison & fallback.
// ===========================================================================
__global__ void __launch_bounds__(128, 3) conv3x3_c32_relu_v5_kernel(
    const __half* __restrict__ in_nhwc,
    const __half* __restrict__ w_kio,
    const __half* __restrict__ bias,
    __half* __restrict__ out_nhwc,
    int w, int h, int grid_x, int grid_y, int swizzle_log2
) {
    int tile_x, tile_y;
    if (!swizzle_cta_2d(grid_x, grid_y, swizzle_log2, tile_x, tile_y)) return;

    __shared__ alignas(16) __half s_in[IN_H][IN_W][IN_STRIDE];
    __shared__ alignas(16) __half s_w[9][C][W_STRIDE];
    __shared__ __half s_b[C];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int bx = tile_x * TILE_W;
    const int by = tile_y * TILE_H;

    const uint4* w_vec = reinterpret_cast<const uint4*>(w_kio);
    #pragma unroll
    for (int i = tid; i < (9 * C * C) / 8; i += 128) {
        const int elem = i * 8;
        const int kp = elem >> 10;
        const int rem = elem & 1023;
        cp_async16(&s_w[kp][rem >> 5][rem & 31], &w_vec[i]);
    }
    if (tid < C) s_b[tid] = bias[tid];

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
            cp_async16(&s_in[sy][sx][c8], in_nhwc + (static_cast<size_t>(gy) * w + gx) * C + c8);
        } else {
            *reinterpret_cast<uint4*>(&s_in[sy][sx][c8]) = zero4;
        }
    }
    cp_async_commit();
    cp_async_wait_all();
    __syncthreads();

    const int ry0 = warp_id * 2;
    const int ry1 = ry0 + 1;

    wmma::fragment<wmma::accumulator, 16, 16, 16, __half> acc[2][2];
    #pragma unroll
    for (int r = 0; r < 2; ++r)
        #pragma unroll
        for (int n = 0; n < 2; ++n)
            wmma::fill_fragment(acc[r][n], __float2half(0.0f));

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag[2][2];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag[2][2];

    #pragma unroll
    for (int ky = 0; ky < 3; ++ky) {
        #pragma unroll
        for (int kx = 0; kx < 3; ++kx) {
            const int kp = ky * 3 + kx;
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int sy = (r == 0 ? ry0 : ry1) + ky;
                wmma::load_matrix_sync(a_frag[r][0], &s_in[sy][kx][0], IN_STRIDE);
                wmma::load_matrix_sync(a_frag[r][1], &s_in[sy][kx][16], IN_STRIDE);
            }
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                wmma::load_matrix_sync(b_frag[0][n], &s_w[kp][0][n * 16], W_STRIDE);
                wmma::load_matrix_sync(b_frag[1][n], &s_w[kp][16][n * 16], W_STRIDE);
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

    __half* s_acc = reinterpret_cast<__half*>(s_w);
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int ry = r == 0 ? ry0 : ry1;
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            wmma::store_matrix_sync(&s_acc[(ry * TILE_W) * C + n * 16], acc[r][n], C, wmma::mem_row_major);
        }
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
            const uint4 av = *reinterpret_cast<const uint4*>(s_acc + (i << 3));
            const __half2* ah2 = reinterpret_cast<const __half2*>(&av);
            const __half2* bh2 = reinterpret_cast<const __half2*>(&s_b[c8]);
            const __half2 zero2 = __float2half2_rn(0.0f);
            uint4 packed;
            __half2* oh2 = reinterpret_cast<__half2*>(&packed);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                oh2[j] = __hmax2(__hadd2(ah2[j], bh2[j]), zero2);
            }
            *reinterpret_cast<uint4*>(out_nhwc + (static_cast<size_t>(gy) * w + gx) * C + c8) = packed;
        }
    }
}

template <int GATE_KIND>
__global__ void __launch_bounds__(128, 3) conv3x3_c32_res_gate_v5_kernel(
    const __half* __restrict__ x_nhwc,
    const __half* __restrict__ h_nhwc,
    const __half* __restrict__ w2_kio,
    const __half* __restrict__ b2,
    const __half* __restrict__ wg_io,
    const __half* __restrict__ bg,
    __half* __restrict__ out_nhwc,
    int w, int h, int grid_x, int grid_y, int swizzle_log2
) {
    int tile_x, tile_y;
    if (!swizzle_cta_2d(grid_x, grid_y, swizzle_log2, tile_x, tile_y)) return;

    __shared__ alignas(16) __half s_in[IN_H][IN_W][IN_STRIDE];
    __shared__ alignas(16) __half s_w[9][C][W_STRIDE];
    __shared__ __half s_b2[C];
    __shared__ __half s_bg[C];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int bx = tile_x * TILE_W;
    const int by = tile_y * TILE_H;

    const uint4* w_vec = reinterpret_cast<const uint4*>(w2_kio);
    #pragma unroll
    for (int i = tid; i < (9 * C * C) / 8; i += 128) {
        const int elem = i * 8;
        const int kp = elem >> 10;
        const int rem = elem & 1023;
        cp_async16(&s_w[kp][rem >> 5][rem & 31], &w_vec[i]);
    }
    if (tid < C) {
        s_b2[tid] = b2[tid];
        if constexpr (GATE_KIND != 0) s_bg[tid] = bg[tid];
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
            cp_async16(&s_in[sy][sx][c8], h_nhwc + (static_cast<size_t>(gy) * w + gx) * C + c8);
        } else {
            *reinterpret_cast<uint4*>(&s_in[sy][sx][c8]) = zero4;
        }
    }
    cp_async_commit();
    cp_async_wait_all();
    __syncthreads();

    const int ry0 = warp_id * 2;
    const int ry1 = ry0 + 1;

    wmma::fragment<wmma::accumulator, 16, 16, 16, __half> acc[2][2];
    #pragma unroll
    for (int r = 0; r < 2; ++r)
        #pragma unroll
        for (int n = 0; n < 2; ++n)
            wmma::fill_fragment(acc[r][n], __float2half(0.0f));

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag[2][2];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag[2][2];

    #pragma unroll
    for (int ky = 0; ky < 3; ++ky) {
        #pragma unroll
        for (int kx = 0; kx < 3; ++kx) {
            const int kp = ky * 3 + kx;
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int sy = (r == 0 ? ry0 : ry1) + ky;
                wmma::load_matrix_sync(a_frag[r][0], &s_in[sy][kx][0], IN_STRIDE);
                wmma::load_matrix_sync(a_frag[r][1], &s_in[sy][kx][16], IN_STRIDE);
            }
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                wmma::load_matrix_sync(b_frag[0][n], &s_w[kp][0][n * 16], W_STRIDE);
                wmma::load_matrix_sync(b_frag[1][n], &s_w[kp][16][n * 16], W_STRIDE);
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

    __half* s_res_h = reinterpret_cast<__half*>(s_w);
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int ry = r == 0 ? ry0 : ry1;
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            wmma::store_matrix_sync(&s_res_h[(ry * TILE_W) * C + n * 16], acc[r][n], C, wmma::mem_row_major);
        }
    }
    __syncthreads();

    if constexpr (GATE_KIND == 0) {
        #pragma unroll
        for (int i = tid; i < (TILE_H * TILE_W * C) / 8; i += 128) {
            const int pix = i >> 2;
            const int c8 = (i & 3) << 3;
            const int ly = pix / TILE_W;
            const int lx = pix % TILE_W;
            const int gy = by + ly;
            const int gx = bx + lx;
            if (gx < w && gy < h) {
                const size_t offset = (static_cast<size_t>(gy) * w + gx) * C + c8;
                const uint4 xv = *reinterpret_cast<const uint4*>(x_nhwc + offset);
                const uint4 rv = *reinterpret_cast<const uint4*>(s_res_h + (i << 3));
                const __half2* xh = reinterpret_cast<const __half2*>(&xv);
                const __half2* rh = reinterpret_cast<const __half2*>(&rv);
                const __half2* bh = reinterpret_cast<const __half2*>(&s_b2[c8]);
                uint4 packed;
                __half2* oh = reinterpret_cast<__half2*>(&packed);
                #pragma unroll
                for (int j = 0; j < 4; ++j) oh[j] = __hadd2(xh[j], __hadd2(rh[j], bh[j]));
                *reinterpret_cast<uint4*>(out_nhwc + offset) = packed;
            }
        }
    } else {
        #pragma unroll
        for (int i = tid; i < (TILE_H * TILE_W * C) / 8; i += 128) {
            const int pix = i >> 2;
            const int c8 = (i & 3) << 3;
            const int ly = pix / TILE_W;
            const int lx = pix % TILE_W;
            const uint4 rv = *reinterpret_cast<const uint4*>(s_res_h + (i << 3));
            const __half2* rh = reinterpret_cast<const __half2*>(&rv);
            const __half2* bh = reinterpret_cast<const __half2*>(&s_b2[c8]);
            uint4 packed;
            __half2* oh = reinterpret_cast<__half2*>(&packed);
            #pragma unroll
            for (int j = 0; j < 4; ++j) oh[j] = __hadd2(rh[j], bh[j]);
            *reinterpret_cast<uint4*>(&s_in[ly][lx][c8]) = packed;
        }
        __half* s_wg = reinterpret_cast<__half*>(s_w) + 8192;
        const uint4* wg_vec = reinterpret_cast<const uint4*>(wg_io);
        #pragma unroll
        for (int i = tid; i < (C * C) / 8; i += 128) {
            const int elem = i * 8;
            cp_async16(s_wg + (elem >> 5) * W_STRIDE + (elem & 31), &wg_vec[i]);
        }
        cp_async_commit();
        cp_async_wait_all();
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, __half> gacc[2][2];
        #pragma unroll
        for (int r = 0; r < 2; ++r)
            #pragma unroll
            for (int n = 0; n < 2; ++n)
                wmma::fill_fragment(gacc[r][n], __float2half(0.0f));

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> ga[2][2];
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> gb[2][2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int sy = r == 0 ? ry0 : ry1;
            wmma::load_matrix_sync(ga[r][0], &s_in[sy][0][0], IN_STRIDE);
            wmma::load_matrix_sync(ga[r][1], &s_in[sy][0][16], IN_STRIDE);
        }
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            wmma::load_matrix_sync(gb[0][n], s_wg + n * 16, W_STRIDE);
            wmma::load_matrix_sync(gb[1][n], s_wg + 16 * W_STRIDE + n * 16, W_STRIDE);
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                wmma::mma_sync(gacc[r][n], ga[r][0], gb[0][n], gacc[r][n]);
                wmma::mma_sync(gacc[r][n], ga[r][1], gb[1][n], gacc[r][n]);
            }
        }
        __syncthreads();

        __half* s_gh = reinterpret_cast<__half*>(s_w);
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int ry = r == 0 ? ry0 : ry1;
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                wmma::store_matrix_sync(&s_gh[(ry * TILE_W) * C + n * 16], gacc[r][n], C, wmma::mem_row_major);
            }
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
                const size_t offset = (static_cast<size_t>(gy) * w + gx) * C + c8;
                const uint4 xv = *reinterpret_cast<const uint4*>(x_nhwc + offset);
                const uint4 rv = *reinterpret_cast<const uint4*>(&s_in[ly][lx][c8]);
                const uint4 gv = *reinterpret_cast<const uint4*>(s_gh + (i << 3));
                const __half2* xh = reinterpret_cast<const __half2*>(&xv);
                const __half2* rh = reinterpret_cast<const __half2*>(&rv);
                const __half2* gh = reinterpret_cast<const __half2*>(&gv);
                const __half2* bh = reinterpret_cast<const __half2*>(&s_bg[c8]);
                uint4 packed;
                __half2* oh = reinterpret_cast<__half2*>(&packed);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __half22float2(xh[j]);
                    float2 rf = __half22float2(rh[j]);
                    float2 gf = __half22float2(gh[j]);
                    float2 bf = __half22float2(bh[j]);
                    float p0 = gf.x + bf.x;
                    float p1 = gf.y + bf.y;
                    if constexpr (GATE_KIND == 2) {
                        p0 = 0.5f * fast_tanh(p0);
                        p1 = 0.5f * fast_tanh(p1);
                    }
                    oh[j] = __floats2half2_rn((xf.x + rf.x) * (1.0f + p0),
                                              (xf.y + rf.y) * (1.0f + p1));
                }
                *reinterpret_cast<uint4*>(out_nhwc + offset) = packed;
            }
        }
    }
}

// ===========================================================================
// Variant 3: Ampere / Ada / Blackwell (sm_80+) Pipelined MMA v7
// - Uses double-buffered cp.async weight staging s_w[2][32][40] (5,120 B)
// - Uses direct PTX ldmatrix.x4 + mma.sync.aligned.m16n8k16.f16
// - Writes directly from registers (no s_acc staging buffer, no output barrier!)
// - Total SMEM: ~19.6 KB/CTA (fits up to 5 CTAs/SM on 100 KB SMEM/SM vs 2 CTAs/SM for v5!)
// ===========================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ void ldmatrix_x4(uint32_t d[4], const void* smem_ptr) {
    unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(smem)
    );
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t d[4], const void* smem_ptr) {
    unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(smem)
    );
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    uint32_t d[2], const uint32_t a[4], const uint32_t b0, const uint32_t b1, const uint32_t c[2]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
        : "=r"(d[0]), "=r"(d[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1),
          "r"(c[0]), "r"(c[1])
    );
}

__device__ __forceinline__ void cp_async16_ca(void* smem_ptr, const void* glob_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem), "l"(glob_ptr));
#else
    *reinterpret_cast<uint4*>(smem_ptr) = __ldg(reinterpret_cast<const uint4*>(glob_ptr));
#endif
}

__device__ __forceinline__ void issue_load_w_slice(
    __half s_w_dst[C][W_STRIDE], const __half* __restrict__ w_src_kp, int tid
) {
    const uint4* w_vec = reinterpret_cast<const uint4*>(w_src_kp);
    const int elem = tid * 8;
    // Cache weights in L1+L2 (cp.async.ca) so resident CTAs share the 2 KB kernel slice.
    cp_async16_ca(&s_w_dst[elem >> 5][elem & 31], &w_vec[tid]);
}

#endif

__global__ void __launch_bounds__(128, 4) conv3x3_c32_relu_mma_v7_kernel(
    const __half* __restrict__ in_nhwc,
    const __half* __restrict__ w_kio,
    const __half* __restrict__ bias,
    __half* __restrict__ out_nhwc,
    int w, int h, int grid_x, int grid_y, int swizzle_log2
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int tile_x, tile_y;
    if (!swizzle_cta_2d(grid_x, grid_y, swizzle_log2, tile_x, tile_y)) return;

    __shared__ alignas(16) __half s_in[IN_H][IN_W][IN_STRIDE];
    __shared__ union {
        alignas(16) __half w[2][C][W_STRIDE];          // 5,120 B
        alignas(16) __half acc[TILE_H * TILE_W * C];   // 8,192 B
    } s_work;
    __shared__ alignas(16) __half s_b[C];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int bx = tile_x * TILE_W;
    const int by = tile_y * TILE_H;

    // Prefetch bias + kp=0 weight slice (L1-cached) + input tile (L2-streaming).
    if (tid < C) s_b[tid] = bias[tid];
    issue_load_w_slice(s_work.w[0], w_kio, tid);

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
            cp_async16(&s_in[sy][sx][c8], in_nhwc + (static_cast<size_t>(gy) * w + gx) * C + c8);
        } else {
            *reinterpret_cast<uint4*>(&s_in[sy][sx][c8]) = zero4;
        }
    }
    cp_async_commit();
    cp_async_wait_all();
    __syncthreads();

    const int ry0 = warp_id * 2;
    const int ry1 = ry0 + 1;
    const int a_row = lane & 15;
    const int a_col = (lane >> 4) << 3;
    const int b_row = lane & 15;
    const int b_col = (lane >> 4) << 3;

    uint32_t acc[2][4][2] = {};

    #pragma unroll
    for (int kp = 0; kp < 9; ++kp) {
        const int ky = kp / 3;
        const int kx = kp - ky * 3;
        const int cur = kp & 1;
        const int nxt = cur ^ 1;

        if (kp + 1 < 9) {
            issue_load_w_slice(s_work.w[nxt], w_kio + (kp + 1) * C * C, tid);
            cp_async_commit();
        }

        uint32_t a0[2][4], a1[2][4];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int sy = (r == 0 ? ry0 : ry1) + ky;
            ldmatrix_x4(a0[r], &s_in[sy][kx + a_row][a_col]);
            ldmatrix_x4(a1[r], &s_in[sy][kx + a_row][16 + a_col]);
        }

        uint32_t b_k0_p0[4], b_k0_p1[4], b_k1_p0[4], b_k1_p1[4];
        ldmatrix_x4_trans(b_k0_p0, &s_work.w[cur][b_row][b_col]);
        ldmatrix_x4_trans(b_k0_p1, &s_work.w[cur][b_row][16 + b_col]);
        ldmatrix_x4_trans(b_k1_p0, &s_work.w[cur][16 + b_row][b_col]);
        ldmatrix_x4_trans(b_k1_p1, &s_work.w[cur][16 + b_row][16 + b_col]);

        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            mma_m16n8k16_f16(acc[r][0], a0[r], b_k0_p0[0], b_k0_p0[1], acc[r][0]);
            mma_m16n8k16_f16(acc[r][1], a0[r], b_k0_p0[2], b_k0_p0[3], acc[r][1]);
            mma_m16n8k16_f16(acc[r][2], a0[r], b_k0_p1[0], b_k0_p1[1], acc[r][2]);
            mma_m16n8k16_f16(acc[r][3], a0[r], b_k0_p1[2], b_k0_p1[3], acc[r][3]);

            mma_m16n8k16_f16(acc[r][0], a1[r], b_k1_p0[0], b_k1_p0[1], acc[r][0]);
            mma_m16n8k16_f16(acc[r][1], a1[r], b_k1_p0[2], b_k1_p0[3], acc[r][1]);
            mma_m16n8k16_f16(acc[r][2], a1[r], b_k1_p1[0], b_k1_p1[1], acc[r][2]);
            mma_m16n8k16_f16(acc[r][3], a1[r], b_k1_p1[2], b_k1_p1[3], acc[r][3]);
        }

        if (kp + 1 < 9) {
            cp_async_wait_all();
            __syncthreads();
        }
    }
    __syncthreads();

    // Stage accumulators through s_work.acc for coalesced 16-byte uint4 global stores.
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int c_off0 = tig * 2;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int ly = (r == 0 ? ry0 : ry1);
        __half2* d0 = reinterpret_cast<__half2*>(&s_work.acc[(ly * TILE_W + group) * C + c_off0]);
        __half2* d1 = reinterpret_cast<__half2*>(&s_work.acc[(ly * TILE_W + group + 8) * C + c_off0]);
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            d0[nt * 4] = *reinterpret_cast<const __half2*>(&acc[r][nt][0]);
            d1[nt * 4] = *reinterpret_cast<const __half2*>(&acc[r][nt][1]);
        }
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
            const uint4 av = *reinterpret_cast<const uint4*>(s_work.acc + (i << 3));
            const __half2* ah2 = reinterpret_cast<const __half2*>(&av);
            const __half2* bh2 = reinterpret_cast<const __half2*>(&s_b[c8]);
            const __half2 zero2 = __float2half2_rn(0.0f);
            uint4 packed;
            __half2* oh2 = reinterpret_cast<__half2*>(&packed);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                oh2[j] = __hmax2(__hadd2(ah2[j], bh2[j]), zero2);
            }
            *reinterpret_cast<uint4*>(out_nhwc + (static_cast<size_t>(gy) * w + gx) * C + c8) = packed;
        }
    }
#endif
}

template <int GATE_KIND>
__global__ void __launch_bounds__(128, 4) conv3x3_c32_res_gate_mma_v7_kernel(
    const __half* __restrict__ x_nhwc,
    const __half* __restrict__ h_nhwc,
    const __half* __restrict__ w2_kio,
    const __half* __restrict__ b2,
    const __half* __restrict__ wg_io,
    const __half* __restrict__ bg,
    __half* __restrict__ out_nhwc,
    int w, int h, int grid_x, int grid_y, int swizzle_log2
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int tile_x, tile_y;
    if (!swizzle_cta_2d(grid_x, grid_y, swizzle_log2, tile_x, tile_y)) return;

    __shared__ alignas(16) __half s_in[IN_H][IN_W][IN_STRIDE];
    __shared__ union {
        alignas(16) __half w[2][C][W_STRIDE];          // 5,120 B
        alignas(16) __half acc[TILE_H * TILE_W * C];   // 8,192 B
    } s_work;
    __shared__ alignas(16) __half s_b2[C];
    __shared__ alignas(16) __half s_bg[C];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int bx = tile_x * TILE_W;
    const int by = tile_y * TILE_H;

    if (tid < C) {
        s_b2[tid] = b2[tid];
        if constexpr (GATE_KIND != 0) s_bg[tid] = bg[tid];
    }
    issue_load_w_slice(s_work.w[0], w2_kio, tid);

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
            cp_async16(&s_in[sy][sx][c8], h_nhwc + (static_cast<size_t>(gy) * w + gx) * C + c8);
        } else {
            *reinterpret_cast<uint4*>(&s_in[sy][sx][c8]) = zero4;
        }
    }
    cp_async_commit();
    cp_async_wait_all();
    __syncthreads();

    const int ry0 = warp_id * 2;
    const int ry1 = ry0 + 1;
    const int a_row = lane & 15;
    const int a_col = (lane >> 4) << 3;
    const int b_row = lane & 15;
    const int b_col = (lane >> 4) << 3;

    uint32_t acc[2][4][2] = {};

    #pragma unroll
    for (int kp = 0; kp < 9; ++kp) {
        const int ky = kp / 3;
        const int kx = kp - ky * 3;
        const int cur = kp & 1;
        const int nxt = cur ^ 1;

        if (kp + 1 < 9) {
            issue_load_w_slice(s_work.w[nxt], w2_kio + (kp + 1) * C * C, tid);
            cp_async_commit();
        }

        uint32_t a0[2][4], a1[2][4];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int sy = (r == 0 ? ry0 : ry1) + ky;
            ldmatrix_x4(a0[r], &s_in[sy][kx + a_row][a_col]);
            ldmatrix_x4(a1[r], &s_in[sy][kx + a_row][16 + a_col]);
        }

        uint32_t b_k0_p0[4], b_k0_p1[4], b_k1_p0[4], b_k1_p1[4];
        ldmatrix_x4_trans(b_k0_p0, &s_work.w[cur][b_row][b_col]);
        ldmatrix_x4_trans(b_k0_p1, &s_work.w[cur][b_row][16 + b_col]);
        ldmatrix_x4_trans(b_k1_p0, &s_work.w[cur][16 + b_row][b_col]);
        ldmatrix_x4_trans(b_k1_p1, &s_work.w[cur][16 + b_row][16 + b_col]);

        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            mma_m16n8k16_f16(acc[r][0], a0[r], b_k0_p0[0], b_k0_p0[1], acc[r][0]);
            mma_m16n8k16_f16(acc[r][1], a0[r], b_k0_p0[2], b_k0_p0[3], acc[r][1]);
            mma_m16n8k16_f16(acc[r][2], a0[r], b_k0_p1[0], b_k0_p1[1], acc[r][2]);
            mma_m16n8k16_f16(acc[r][3], a0[r], b_k0_p1[2], b_k0_p1[3], acc[r][3]);

            mma_m16n8k16_f16(acc[r][0], a1[r], b_k1_p0[0], b_k1_p0[1], acc[r][0]);
            mma_m16n8k16_f16(acc[r][1], a1[r], b_k1_p0[2], b_k1_p0[3], acc[r][1]);
            mma_m16n8k16_f16(acc[r][2], a1[r], b_k1_p1[0], b_k1_p1[1], acc[r][2]);
            mma_m16n8k16_f16(acc[r][3], a1[r], b_k1_p1[2], b_k1_p1[3], acc[r][3]);
        }

        if (kp + 1 < 9) {
            cp_async_wait_all();
            __syncthreads();
        }
    }

    const int group = lane >> 2;
    const int tig = lane & 3;
    const int c_off0 = tig * 2;
    const __half2 bv0 = *reinterpret_cast<const __half2*>(&s_b2[c_off0 + 0]);
    const __half2 bv1 = *reinterpret_cast<const __half2*>(&s_b2[c_off0 + 8]);
    const __half2 bv2 = *reinterpret_cast<const __half2*>(&s_b2[c_off0 + 16]);
    const __half2 bv3 = *reinterpret_cast<const __half2*>(&s_b2[c_off0 + 24]);

    if constexpr (GATE_KIND == 0) {
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int ly = (r == 0 ? ry0 : ry1);
            __half2* d0 = reinterpret_cast<__half2*>(&s_work.acc[(ly * TILE_W + group) * C + c_off0]);
            __half2* d1 = reinterpret_cast<__half2*>(&s_work.acc[(ly * TILE_W + group + 8) * C + c_off0]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                d0[nt * 4] = *reinterpret_cast<const __half2*>(&acc[r][nt][0]);
                d1[nt * 4] = *reinterpret_cast<const __half2*>(&acc[r][nt][1]);
            }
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
                const size_t offset = (static_cast<size_t>(gy) * w + gx) * C + c8;
                const uint4 xv = *reinterpret_cast<const uint4*>(x_nhwc + offset);
                const uint4 rv = *reinterpret_cast<const uint4*>(s_work.acc + (i << 3));
                const __half2* xh = reinterpret_cast<const __half2*>(&xv);
                const __half2* rh = reinterpret_cast<const __half2*>(&rv);
                const __half2* bh = reinterpret_cast<const __half2*>(&s_b2[c8]);
                uint4 packed;
                __half2* oh = reinterpret_cast<__half2*>(&packed);
                #pragma unroll
                for (int j = 0; j < 4; ++j) oh[j] = __hadd2(xh[j], __hadd2(rh[j], bh[j]));
                *reinterpret_cast<uint4*>(out_nhwc + offset) = packed;
            }
        }
    } else {
        // Store r = conv2 + b2 into s_in[0..7][0..15][0..31], load wg into s_work.w[0].
        __syncthreads();
        issue_load_w_slice(s_work.w[0], wg_io, tid);
        cp_async_commit();

        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int ly = (r == 0 ? ry0 : ry1);
            __half2* d0 = reinterpret_cast<__half2*>(&s_in[ly][group][c_off0]);
            d0[0] = __hadd2(*reinterpret_cast<const __half2*>(&acc[r][0][0]), bv0);
            d0[4] = __hadd2(*reinterpret_cast<const __half2*>(&acc[r][1][0]), bv1);
            d0[8] = __hadd2(*reinterpret_cast<const __half2*>(&acc[r][2][0]), bv2);
            d0[12] = __hadd2(*reinterpret_cast<const __half2*>(&acc[r][3][0]), bv3);

            __half2* d1 = reinterpret_cast<__half2*>(&s_in[ly][group + 8][c_off0]);
            d1[0] = __hadd2(*reinterpret_cast<const __half2*>(&acc[r][0][1]), bv0);
            d1[4] = __hadd2(*reinterpret_cast<const __half2*>(&acc[r][1][1]), bv1);
            d1[8] = __hadd2(*reinterpret_cast<const __half2*>(&acc[r][2][1]), bv2);
            d1[12] = __hadd2(*reinterpret_cast<const __half2*>(&acc[r][3][1]), bv3);
        }
        cp_async_wait_all();
        __syncthreads();

        uint32_t gacc[2][4][2] = {};
        uint32_t b_k0_p0[4], b_k0_p1[4], b_k1_p0[4], b_k1_p1[4];
        ldmatrix_x4_trans(b_k0_p0, &s_work.w[0][b_row][b_col]);
        ldmatrix_x4_trans(b_k0_p1, &s_work.w[0][b_row][16 + b_col]);
        ldmatrix_x4_trans(b_k1_p0, &s_work.w[0][16 + b_row][b_col]);
        ldmatrix_x4_trans(b_k1_p1, &s_work.w[0][16 + b_row][16 + b_col]);

        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int sy = (r == 0 ? ry0 : ry1);
            uint32_t a0[4], a1[4];
            ldmatrix_x4(a0, &s_in[sy][a_row][a_col]);
            ldmatrix_x4(a1, &s_in[sy][a_row][16 + a_col]);

            mma_m16n8k16_f16(gacc[r][0], a0, b_k0_p0[0], b_k0_p0[1], gacc[r][0]);
            mma_m16n8k16_f16(gacc[r][1], a0, b_k0_p0[2], b_k0_p0[3], gacc[r][1]);
            mma_m16n8k16_f16(gacc[r][2], a0, b_k0_p1[0], b_k0_p1[1], gacc[r][2]);
            mma_m16n8k16_f16(gacc[r][3], a0, b_k0_p1[2], b_k0_p1[3], gacc[r][3]);

            mma_m16n8k16_f16(gacc[r][0], a1, b_k1_p0[0], b_k1_p0[1], gacc[r][0]);
            mma_m16n8k16_f16(gacc[r][1], a1, b_k1_p0[2], b_k1_p0[3], gacc[r][1]);
            mma_m16n8k16_f16(gacc[r][2], a1, b_k1_p1[0], b_k1_p1[1], gacc[r][2]);
            mma_m16n8k16_f16(gacc[r][3], a1, b_k1_p1[2], b_k1_p1[3], gacc[r][3]);
        }
        __syncthreads();

        // Stage gate output through s_work.acc for coalesced 16-byte uint4 global loads/stores.
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int ly = (r == 0 ? ry0 : ry1);
            __half2* d0 = reinterpret_cast<__half2*>(&s_work.acc[(ly * TILE_W + group) * C + c_off0]);
            __half2* d1 = reinterpret_cast<__half2*>(&s_work.acc[(ly * TILE_W + group + 8) * C + c_off0]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                d0[nt * 4] = *reinterpret_cast<const __half2*>(&gacc[r][nt][0]);
                d1[nt * 4] = *reinterpret_cast<const __half2*>(&gacc[r][nt][1]);
            }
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
                const size_t offset = (static_cast<size_t>(gy) * w + gx) * C + c8;
                const uint4 xv = *reinterpret_cast<const uint4*>(x_nhwc + offset);
                const uint4 rv = *reinterpret_cast<const uint4*>(&s_in[ly][lx][c8]);
                const uint4 gv = *reinterpret_cast<const uint4*>(s_work.acc + (i << 3));
                const __half2* xh = reinterpret_cast<const __half2*>(&xv);
                const __half2* rh = reinterpret_cast<const __half2*>(&rv);
                const __half2* gh = reinterpret_cast<const __half2*>(&gv);
                const __half2* bh = reinterpret_cast<const __half2*>(&s_bg[c8]);
                uint4 packed;
                __half2* oh = reinterpret_cast<__half2*>(&packed);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __half22float2(xh[j]);
                    float2 rf = __half22float2(rh[j]);
                    float2 gf = __half22float2(gh[j]);
                    float2 bf = __half22float2(bh[j]);
                    float p0 = gf.x + bf.x;
                    float p1 = gf.y + bf.y;
                    if constexpr (GATE_KIND == 2) {
                        p0 = 0.5f * fast_tanh(p0);
                        p1 = 0.5f * fast_tanh(p1);
                    }
                    oh[j] = __floats2half2_rn((xf.x + rf.x) * (1.0f + p0),
                                              (xf.y + rf.y) * (1.0f + p1));
                }
                *reinterpret_cast<uint4*>(out_nhwc + offset) = packed;
            }
        }
    }
#endif
}

// ===========================================================================
// Variant 4: Ada Lovelace / Ampere (sm_80+) Large-Tile MMA v8 (16x16, 256 thr)
// - Cuts weight loads 2x, reduces input halo overhead 1.406x -> 1.266x,
//   and halves CTA launch count.
// - SMEM: s_in[18][18][40] (25.9 KB) + union s_work (16.4 KB) = 42.4 KB/CTA
//   -> 2 CTAs/SM (512 threads/SM) on 100 KB SMEM/SM.
// ===========================================================================
constexpr int T8_H = 16;
constexpr int T8_W = 16;
[[maybe_unused]] constexpr int IN8_H = T8_H + 2;  // 18
[[maybe_unused]] constexpr int IN8_W = T8_W + 2;  // 18

__global__ void __launch_bounds__(256, 2) conv3x3_c32_relu_mma_v8_16x16_kernel(
    const __half* __restrict__ in_nhwc,
    const __half* __restrict__ w_kio,
    const __half* __restrict__ bias,
    __half* __restrict__ out_nhwc,
    int w, int h, int grid_x, int grid_y, int swizzle_log2
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int tile_x, tile_y;
    if (!swizzle_cta_2d(grid_x, grid_y, swizzle_log2, tile_x, tile_y)) return;

    __shared__ alignas(16) __half s_in[IN8_H][IN8_W][IN_STRIDE];
    __shared__ union {
        alignas(16) __half w[2][C][W_STRIDE];       // 5,120 B
        alignas(16) __half acc[T8_H * T8_W * C];    // 16,384 B
    } s_work;
    __shared__ alignas(16) __half s_b[C];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int bx = tile_x * T8_W;
    const int by = tile_y * T8_H;

    if (tid < C) s_b[tid] = bias[tid];
    if (tid < 128) issue_load_w_slice(s_work.w[0], w_kio, tid);

    const int in_vecs = IN8_H * IN8_W * (C / 8);
    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    for (int i = tid; i < in_vecs; i += 256) {
        const int pix = i >> 2;
        const int c8 = (i & 3) << 3;
        const int sy = pix / IN8_W;
        const int sx = pix % IN8_W;
        const int gy = by + sy - 1;
        const int gx = bx + sx - 1;
        if (gx >= 0 && gx < w && gy >= 0 && gy < h) {
            cp_async16(&s_in[sy][sx][c8], in_nhwc + (static_cast<size_t>(gy) * w + gx) * C + c8);
        } else {
            *reinterpret_cast<uint4*>(&s_in[sy][sx][c8]) = zero4;
        }
    }
    cp_async_commit();
    cp_async_wait_all();
    __syncthreads();

    const int ry0 = warp_id * 2;
    const int ry1 = ry0 + 1;
    const int a_row = lane & 15;
    const int a_col = (lane >> 4) << 3;
    const int b_row = lane & 15;
    const int b_col = (lane >> 4) << 3;

    uint32_t acc[2][4][2] = {};

    #pragma unroll
    for (int kp = 0; kp < 9; ++kp) {
        const int ky = kp / 3;
        const int kx = kp - ky * 3;
        const int cur = kp & 1;
        const int nxt = cur ^ 1;

        if (kp + 1 < 9) {
            if (tid < 128) issue_load_w_slice(s_work.w[nxt], w_kio + (kp + 1) * C * C, tid);
            cp_async_commit();
        }

        uint32_t a0[2][4], a1[2][4];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int sy = (r == 0 ? ry0 : ry1) + ky;
            ldmatrix_x4(a0[r], &s_in[sy][kx + a_row][a_col]);
            ldmatrix_x4(a1[r], &s_in[sy][kx + a_row][16 + a_col]);
        }

        uint32_t b_k0_p0[4], b_k0_p1[4], b_k1_p0[4], b_k1_p1[4];
        ldmatrix_x4_trans(b_k0_p0, &s_work.w[cur][b_row][b_col]);
        ldmatrix_x4_trans(b_k0_p1, &s_work.w[cur][b_row][16 + b_col]);
        ldmatrix_x4_trans(b_k1_p0, &s_work.w[cur][16 + b_row][b_col]);
        ldmatrix_x4_trans(b_k1_p1, &s_work.w[cur][16 + b_row][16 + b_col]);

        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            mma_m16n8k16_f16(acc[r][0], a0[r], b_k0_p0[0], b_k0_p0[1], acc[r][0]);
            mma_m16n8k16_f16(acc[r][1], a0[r], b_k0_p0[2], b_k0_p0[3], acc[r][1]);
            mma_m16n8k16_f16(acc[r][2], a0[r], b_k0_p1[0], b_k0_p1[1], acc[r][2]);
            mma_m16n8k16_f16(acc[r][3], a0[r], b_k0_p1[2], b_k0_p1[3], acc[r][3]);

            mma_m16n8k16_f16(acc[r][0], a1[r], b_k1_p0[0], b_k1_p0[1], acc[r][0]);
            mma_m16n8k16_f16(acc[r][1], a1[r], b_k1_p0[2], b_k1_p0[3], acc[r][1]);
            mma_m16n8k16_f16(acc[r][2], a1[r], b_k1_p1[0], b_k1_p1[1], acc[r][2]);
            mma_m16n8k16_f16(acc[r][3], a1[r], b_k1_p1[2], b_k1_p1[3], acc[r][3]);
        }

        if (kp + 1 < 9) {
            cp_async_wait_all();
            __syncthreads();
        }
    }
    __syncthreads();

    const int group = lane >> 2;
    const int tig = lane & 3;
    const int c_off0 = tig * 2;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int ly = (r == 0 ? ry0 : ry1);
        __half2* d0 = reinterpret_cast<__half2*>(&s_work.acc[(ly * T8_W + group) * C + c_off0]);
        __half2* d1 = reinterpret_cast<__half2*>(&s_work.acc[(ly * T8_W + group + 8) * C + c_off0]);
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            d0[nt * 4] = *reinterpret_cast<const __half2*>(&acc[r][nt][0]);
            d1[nt * 4] = *reinterpret_cast<const __half2*>(&acc[r][nt][1]);
        }
    }
    __syncthreads();

    #pragma unroll
    for (int i = tid; i < (T8_H * T8_W * C) / 8; i += 256) {
        const int pix = i >> 2;
        const int c8 = (i & 3) << 3;
        const int ly = pix / T8_W;
        const int lx = pix % T8_W;
        const int gy = by + ly;
        const int gx = bx + lx;
        if (gx < w && gy < h) {
            const uint4 av = *reinterpret_cast<const uint4*>(s_work.acc + (i << 3));
            const __half2* ah2 = reinterpret_cast<const __half2*>(&av);
            const __half2* bh2 = reinterpret_cast<const __half2*>(&s_b[c8]);
            const __half2 zero2 = __float2half2_rn(0.0f);
            uint4 packed;
            __half2* oh2 = reinterpret_cast<__half2*>(&packed);
            #pragma unroll
            for (int j = 0; j < 4; ++j) oh2[j] = __hmax2(__hadd2(ah2[j], bh2[j]), zero2);
            *reinterpret_cast<uint4*>(out_nhwc + (static_cast<size_t>(gy) * w + gx) * C + c8) = packed;
        }
    }
#endif
}

template <int GATE_KIND>
__global__ void __launch_bounds__(256, 2) conv3x3_c32_res_gate_mma_v8_16x16_kernel(
    const __half* __restrict__ x_nhwc,
    const __half* __restrict__ h_nhwc,
    const __half* __restrict__ w2_kio,
    const __half* __restrict__ b2,
    const __half* __restrict__ wg_io,
    const __half* __restrict__ bg,
    __half* __restrict__ out_nhwc,
    int w, int h, int grid_x, int grid_y, int swizzle_log2
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int tile_x, tile_y;
    if (!swizzle_cta_2d(grid_x, grid_y, swizzle_log2, tile_x, tile_y)) return;

    __shared__ alignas(16) __half s_in[IN8_H][IN8_W][IN_STRIDE];
    __shared__ union {
        alignas(16) __half w[2][C][W_STRIDE];
        alignas(16) __half acc[T8_H * T8_W * C];
    } s_work;
    __shared__ alignas(16) __half s_b2[C];
    __shared__ alignas(16) __half s_bg[C];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int bx = tile_x * T8_W;
    const int by = tile_y * T8_H;

    if (tid < C) {
        s_b2[tid] = b2[tid];
        if constexpr (GATE_KIND != 0) s_bg[tid] = bg[tid];
    }
    if (tid < 128) issue_load_w_slice(s_work.w[0], w2_kio, tid);

    const int in_vecs = IN8_H * IN8_W * (C / 8);
    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    for (int i = tid; i < in_vecs; i += 256) {
        const int pix = i >> 2;
        const int c8 = (i & 3) << 3;
        const int sy = pix / IN8_W;
        const int sx = pix % IN8_W;
        const int gy = by + sy - 1;
        const int gx = bx + sx - 1;
        if (gx >= 0 && gx < w && gy >= 0 && gy < h) {
            cp_async16(&s_in[sy][sx][c8], h_nhwc + (static_cast<size_t>(gy) * w + gx) * C + c8);
        } else {
            *reinterpret_cast<uint4*>(&s_in[sy][sx][c8]) = zero4;
        }
    }
    cp_async_commit();
    cp_async_wait_all();
    __syncthreads();

    const int ry0 = warp_id * 2;
    const int ry1 = ry0 + 1;
    const int a_row = lane & 15;
    const int a_col = (lane >> 4) << 3;
    const int b_row = lane & 15;
    const int b_col = (lane >> 4) << 3;

    uint32_t acc[2][4][2] = {};

    #pragma unroll
    for (int kp = 0; kp < 9; ++kp) {
        const int ky = kp / 3;
        const int kx = kp - ky * 3;
        const int cur = kp & 1;
        const int nxt = cur ^ 1;

        if (kp + 1 < 9) {
            if (tid < 128) issue_load_w_slice(s_work.w[nxt], w2_kio + (kp + 1) * C * C, tid);
            cp_async_commit();
        }

        uint32_t a0[2][4], a1[2][4];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int sy = (r == 0 ? ry0 : ry1) + ky;
            ldmatrix_x4(a0[r], &s_in[sy][kx + a_row][a_col]);
            ldmatrix_x4(a1[r], &s_in[sy][kx + a_row][16 + a_col]);
        }

        uint32_t b_k0_p0[4], b_k0_p1[4], b_k1_p0[4], b_k1_p1[4];
        ldmatrix_x4_trans(b_k0_p0, &s_work.w[cur][b_row][b_col]);
        ldmatrix_x4_trans(b_k0_p1, &s_work.w[cur][b_row][16 + b_col]);
        ldmatrix_x4_trans(b_k1_p0, &s_work.w[cur][16 + b_row][b_col]);
        ldmatrix_x4_trans(b_k1_p1, &s_work.w[cur][16 + b_row][16 + b_col]);

        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            mma_m16n8k16_f16(acc[r][0], a0[r], b_k0_p0[0], b_k0_p0[1], acc[r][0]);
            mma_m16n8k16_f16(acc[r][1], a0[r], b_k0_p0[2], b_k0_p0[3], acc[r][1]);
            mma_m16n8k16_f16(acc[r][2], a0[r], b_k0_p1[0], b_k0_p1[1], acc[r][2]);
            mma_m16n8k16_f16(acc[r][3], a0[r], b_k0_p1[2], b_k0_p1[3], acc[r][3]);

            mma_m16n8k16_f16(acc[r][0], a1[r], b_k1_p0[0], b_k1_p0[1], acc[r][0]);
            mma_m16n8k16_f16(acc[r][1], a1[r], b_k1_p0[2], b_k1_p0[3], acc[r][1]);
            mma_m16n8k16_f16(acc[r][2], a1[r], b_k1_p1[0], b_k1_p1[1], acc[r][2]);
            mma_m16n8k16_f16(acc[r][3], a1[r], b_k1_p1[2], b_k1_p1[3], acc[r][3]);
        }

        if (kp + 1 < 9) {
            cp_async_wait_all();
            __syncthreads();
        }
    }

    const int group = lane >> 2;
    const int tig = lane & 3;
    const int c_off0 = tig * 2;
    const __half2 bv0 = *reinterpret_cast<const __half2*>(&s_b2[c_off0 + 0]);
    const __half2 bv1 = *reinterpret_cast<const __half2*>(&s_b2[c_off0 + 8]);
    const __half2 bv2 = *reinterpret_cast<const __half2*>(&s_b2[c_off0 + 16]);
    const __half2 bv3 = *reinterpret_cast<const __half2*>(&s_b2[c_off0 + 24]);

    if constexpr (GATE_KIND == 0) {
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int ly = (r == 0 ? ry0 : ry1);
            __half2* d0 = reinterpret_cast<__half2*>(&s_work.acc[(ly * T8_W + group) * C + c_off0]);
            __half2* d1 = reinterpret_cast<__half2*>(&s_work.acc[(ly * T8_W + group + 8) * C + c_off0]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                d0[nt * 4] = *reinterpret_cast<const __half2*>(&acc[r][nt][0]);
                d1[nt * 4] = *reinterpret_cast<const __half2*>(&acc[r][nt][1]);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int i = tid; i < (T8_H * T8_W * C) / 8; i += 256) {
            const int pix = i >> 2;
            const int c8 = (i & 3) << 3;
            const int ly = pix / T8_W;
            const int lx = pix % T8_W;
            const int gy = by + ly;
            const int gx = bx + lx;
            if (gx < w && gy < h) {
                const size_t offset = (static_cast<size_t>(gy) * w + gx) * C + c8;
                const uint4 xv = *reinterpret_cast<const uint4*>(x_nhwc + offset);
                const uint4 rv = *reinterpret_cast<const uint4*>(s_work.acc + (i << 3));
                const __half2* xh = reinterpret_cast<const __half2*>(&xv);
                const __half2* rh = reinterpret_cast<const __half2*>(&rv);
                const __half2* bh = reinterpret_cast<const __half2*>(&s_b2[c8]);
                uint4 packed;
                __half2* oh = reinterpret_cast<__half2*>(&packed);
                #pragma unroll
                for (int j = 0; j < 4; ++j) oh[j] = __hadd2(xh[j], __hadd2(rh[j], bh[j]));
                *reinterpret_cast<uint4*>(out_nhwc + offset) = packed;
            }
        }
    } else {
        __syncthreads();
        if (tid < 128) issue_load_w_slice(s_work.w[0], wg_io, tid);
        cp_async_commit();

        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int ly = (r == 0 ? ry0 : ry1);
            __half2* d0 = reinterpret_cast<__half2*>(&s_in[ly][group][c_off0]);
            d0[0] = __hadd2(*reinterpret_cast<const __half2*>(&acc[r][0][0]), bv0);
            d0[4] = __hadd2(*reinterpret_cast<const __half2*>(&acc[r][1][0]), bv1);
            d0[8] = __hadd2(*reinterpret_cast<const __half2*>(&acc[r][2][0]), bv2);
            d0[12] = __hadd2(*reinterpret_cast<const __half2*>(&acc[r][3][0]), bv3);

            __half2* d1 = reinterpret_cast<__half2*>(&s_in[ly][group + 8][c_off0]);
            d1[0] = __hadd2(*reinterpret_cast<const __half2*>(&acc[r][0][1]), bv0);
            d1[4] = __hadd2(*reinterpret_cast<const __half2*>(&acc[r][1][1]), bv1);
            d1[8] = __hadd2(*reinterpret_cast<const __half2*>(&acc[r][2][1]), bv2);
            d1[12] = __hadd2(*reinterpret_cast<const __half2*>(&acc[r][3][1]), bv3);
        }
        cp_async_wait_all();
        __syncthreads();

        uint32_t gacc[2][4][2] = {};
        uint32_t b_k0_p0[4], b_k0_p1[4], b_k1_p0[4], b_k1_p1[4];
        ldmatrix_x4_trans(b_k0_p0, &s_work.w[0][b_row][b_col]);
        ldmatrix_x4_trans(b_k0_p1, &s_work.w[0][b_row][16 + b_col]);
        ldmatrix_x4_trans(b_k1_p0, &s_work.w[0][16 + b_row][b_col]);
        ldmatrix_x4_trans(b_k1_p1, &s_work.w[0][16 + b_row][16 + b_col]);

        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int sy = (r == 0 ? ry0 : ry1);
            uint32_t a0[4], a1[4];
            ldmatrix_x4(a0, &s_in[sy][a_row][a_col]);
            ldmatrix_x4(a1, &s_in[sy][a_row][16 + a_col]);

            mma_m16n8k16_f16(gacc[r][0], a0, b_k0_p0[0], b_k0_p0[1], gacc[r][0]);
            mma_m16n8k16_f16(gacc[r][1], a0, b_k0_p0[2], b_k0_p0[3], gacc[r][1]);
            mma_m16n8k16_f16(gacc[r][2], a0, b_k0_p1[0], b_k0_p1[1], gacc[r][2]);
            mma_m16n8k16_f16(gacc[r][3], a0, b_k0_p1[2], b_k0_p1[3], gacc[r][3]);

            mma_m16n8k16_f16(gacc[r][0], a1, b_k1_p0[0], b_k1_p0[1], gacc[r][0]);
            mma_m16n8k16_f16(gacc[r][1], a1, b_k1_p0[2], b_k1_p0[3], gacc[r][1]);
            mma_m16n8k16_f16(gacc[r][2], a1, b_k1_p1[0], b_k1_p1[1], gacc[r][2]);
            mma_m16n8k16_f16(gacc[r][3], a1, b_k1_p1[2], b_k1_p1[3], gacc[r][3]);
        }
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int ly = (r == 0 ? ry0 : ry1);
            __half2* d0 = reinterpret_cast<__half2*>(&s_work.acc[(ly * T8_W + group) * C + c_off0]);
            __half2* d1 = reinterpret_cast<__half2*>(&s_work.acc[(ly * T8_W + group + 8) * C + c_off0]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                d0[nt * 4] = *reinterpret_cast<const __half2*>(&gacc[r][nt][0]);
                d1[nt * 4] = *reinterpret_cast<const __half2*>(&gacc[r][nt][1]);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int i = tid; i < (T8_H * T8_W * C) / 8; i += 256) {
            const int pix = i >> 2;
            const int c8 = (i & 3) << 3;
            const int ly = pix / T8_W;
            const int lx = pix % T8_W;
            const int gy = by + ly;
            const int gx = bx + lx;
            if (gx < w && gy < h) {
                const size_t offset = (static_cast<size_t>(gy) * w + gx) * C + c8;
                const uint4 xv = *reinterpret_cast<const uint4*>(x_nhwc + offset);
                const uint4 rv = *reinterpret_cast<const uint4*>(&s_in[ly][lx][c8]);
                const uint4 gv = *reinterpret_cast<const uint4*>(s_work.acc + (i << 3));
                const __half2* xh = reinterpret_cast<const __half2*>(&xv);
                const __half2* rh = reinterpret_cast<const __half2*>(&rv);
                const __half2* gh = reinterpret_cast<const __half2*>(&gv);
                const __half2* bh = reinterpret_cast<const __half2*>(&s_bg[c8]);
                uint4 packed;
                __half2* oh = reinterpret_cast<__half2*>(&packed);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __half22float2(xh[j]);
                    float2 rf = __half22float2(rh[j]);
                    float2 gf = __half22float2(gh[j]);
                    float2 bf = __half22float2(bh[j]);
                    float p0 = gf.x + bf.x;
                    float p1 = gf.y + bf.y;
                    if constexpr (GATE_KIND == 2) {
                        p0 = 0.5f * fast_tanh(p0);
                        p1 = 0.5f * fast_tanh(p1);
                    }
                    oh[j] = __floats2half2_rn((xf.x + rf.x) * (1.0f + p0),
                                              (xf.y + rf.y) * (1.0f + p1));
                }
                *reinterpret_cast<uint4*>(out_nhwc + offset) = packed;
            }
        }
    }
#endif
}

// ===========================================================================
// Variant 5: Blackwell (sm_100 / sm_120) TMA Bulk Async + mbarrier + stmatrix
// - Single-thread TMA bulk copy (cp.async.bulk.shared::cta.global) of each
//   contiguous 2,048 B weight slice synchronized via hardware mbarrier parity.
// - Hardware stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 (STSM.16.M88.4)
//   writes accumulator tiles straight into s_work.acc (replaces 16 scalar stores).
// ===========================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900

__device__ __forceinline__ void mbar_init(uint64_t* mbar, uint32_t count) {
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(count));
}

__device__ __forceinline__ void tma_load_2k(void* smem_dst, const void* glob_src, uint64_t* mbar) {
    unsigned saddr = static_cast<unsigned>(__cvta_generic_to_shared(smem_dst));
    unsigned maddr = static_cast<unsigned>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 2048;\n" :: "r"(maddr));
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], 2048, [%2];\n"
        :: "r"(saddr), "l"(glob_src), "r"(maddr)
    );
}

__device__ __forceinline__ void mbar_wait_parity(uint64_t* mbar, uint32_t phase) {
    unsigned maddr = static_cast<unsigned>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "BW_MBAR_WAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        "@!p bra BW_MBAR_WAIT_%=;\n"
        "}\n"
        :: "r"(maddr), "r"(phase)
    );
}

__device__ __forceinline__ void stmatrix_x4(void* smem_dst, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_dst));
    asm volatile(
        "stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1, %2, %3, %4};\n"
        :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
    );
}

#endif

__global__ void __launch_bounds__(128, 4) conv3x3_c32_relu_bw_tma_v9_kernel(
    const __half* __restrict__ in_nhwc,
    const __half* __restrict__ w_kio,
    const __half* __restrict__ bias,
    __half* __restrict__ out_nhwc,
    int w, int h, int grid_x, int grid_y, int swizzle_log2
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    int tile_x, tile_y;
    if (!swizzle_cta_2d(grid_x, grid_y, swizzle_log2, tile_x, tile_y)) return;

    __shared__ alignas(128) __half s_in[IN_H][IN_W][IN_STRIDE];
    __shared__ union {
        alignas(128) __half w[2][C][C];              // 4,096 B contiguous 2 KB slices for TMA
        alignas(128) __half acc[TILE_H * TILE_W * C]; // 8,192 B
    } s_work;
    __shared__ alignas(16) __half s_b[C];
    __shared__ alignas(8) uint64_t mbar[2];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int bx = tile_x * TILE_W;
    const int by = tile_y * TILE_H;

    if (tid == 0) {
        mbar_init(&mbar[0], 1);
        mbar_init(&mbar[1], 1);
    }
    if (tid < C) s_b[tid] = bias[tid];
    __syncthreads();

    uint32_t phase[2] = {0, 0};
    if (tid == 0) tma_load_2k(&s_work.w[0][0][0], w_kio, &mbar[0]);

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
            cp_async16(&s_in[sy][sx][c8], in_nhwc + (static_cast<size_t>(gy) * w + gx) * C + c8);
        } else {
            *reinterpret_cast<uint4*>(&s_in[sy][sx][c8]) = zero4;
        }
    }
    cp_async_commit();
    cp_async_wait_all();
    mbar_wait_parity(&mbar[0], phase[0]);
    phase[0] ^= 1;
    __syncthreads();

    const int ry0 = warp_id * 2;
    const int ry1 = ry0 + 1;
    const int a_row = lane & 15;
    const int a_col = (lane >> 4) << 3;
    const int b_row = lane & 15;
    const int b_col = (lane >> 4) << 3;

    uint32_t acc[2][4][2] = {};

    #pragma unroll
    for (int kp = 0; kp < 9; ++kp) {
        const int ky = kp / 3;
        const int kx = kp - ky * 3;
        const int cur = kp & 1;
        const int nxt = cur ^ 1;

        if (kp + 1 < 9 && tid == 0) {
            tma_load_2k(&s_work.w[nxt][0][0], w_kio + (kp + 1) * C * C, &mbar[nxt]);
        }

        uint32_t a0[2][4], a1[2][4];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int sy = (r == 0 ? ry0 : ry1) + ky;
            ldmatrix_x4(a0[r], &s_in[sy][kx + a_row][a_col]);
            ldmatrix_x4(a1[r], &s_in[sy][kx + a_row][16 + a_col]);
        }

        uint32_t b_k0_p0[4], b_k0_p1[4], b_k1_p0[4], b_k1_p1[4];
        ldmatrix_x4_trans(b_k0_p0, &s_work.w[cur][b_row][b_col]);
        ldmatrix_x4_trans(b_k0_p1, &s_work.w[cur][b_row][16 + b_col]);
        ldmatrix_x4_trans(b_k1_p0, &s_work.w[cur][16 + b_row][b_col]);
        ldmatrix_x4_trans(b_k1_p1, &s_work.w[cur][16 + b_row][16 + b_col]);

        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            mma_m16n8k16_f16(acc[r][0], a0[r], b_k0_p0[0], b_k0_p0[1], acc[r][0]);
            mma_m16n8k16_f16(acc[r][1], a0[r], b_k0_p0[2], b_k0_p0[3], acc[r][1]);
            mma_m16n8k16_f16(acc[r][2], a0[r], b_k0_p1[0], b_k0_p1[1], acc[r][2]);
            mma_m16n8k16_f16(acc[r][3], a0[r], b_k0_p1[2], b_k0_p1[3], acc[r][3]);

            mma_m16n8k16_f16(acc[r][0], a1[r], b_k1_p0[0], b_k1_p0[1], acc[r][0]);
            mma_m16n8k16_f16(acc[r][1], a1[r], b_k1_p0[2], b_k1_p0[3], acc[r][1]);
            mma_m16n8k16_f16(acc[r][2], a1[r], b_k1_p1[0], b_k1_p1[1], acc[r][2]);
            mma_m16n8k16_f16(acc[r][3], a1[r], b_k1_p1[2], b_k1_p1[3], acc[r][3]);
        }

        if (kp + 1 < 9) {
            mbar_wait_parity(&mbar[nxt], phase[nxt]);
            phase[nxt] ^= 1;
            __syncthreads();
        }
    }
    __syncthreads();

    // Hardware stmatrix.x4 writes each warp's 16x32 accumulators into s_work.acc in 2 instructions/row.
    const int st_row = lane & 15;
    const int st_col = (lane >> 4) << 3;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int ly = (r == 0 ? ry0 : ry1);
        stmatrix_x4(&s_work.acc[(ly * TILE_W + st_row) * C + st_col],
                    acc[r][0][0], acc[r][0][1], acc[r][1][0], acc[r][1][1]);
        stmatrix_x4(&s_work.acc[(ly * TILE_W + st_row) * C + 16 + st_col],
                    acc[r][2][0], acc[r][2][1], acc[r][3][0], acc[r][3][1]);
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
            const uint4 av = *reinterpret_cast<const uint4*>(s_work.acc + (i << 3));
            const __half2* ah2 = reinterpret_cast<const __half2*>(&av);
            const __half2* bh2 = reinterpret_cast<const __half2*>(&s_b[c8]);
            const __half2 zero2 = __float2half2_rn(0.0f);
            uint4 packed;
            __half2* oh2 = reinterpret_cast<__half2*>(&packed);
            #pragma unroll
            for (int j = 0; j < 4; ++j) oh2[j] = __hmax2(__hadd2(ah2[j], bh2[j]), zero2);
            *reinterpret_cast<uint4*>(out_nhwc + (static_cast<size_t>(gy) * w + gx) * C + c8) = packed;
        }
    }
#endif
}

template <int GATE_KIND>
__global__ void __launch_bounds__(128, 4) conv3x3_c32_res_gate_bw_tma_v9_kernel(
    const __half* __restrict__ x_nhwc,
    const __half* __restrict__ h_nhwc,
    const __half* __restrict__ w2_kio,
    const __half* __restrict__ b2,
    const __half* __restrict__ wg_io,
    const __half* __restrict__ bg,
    __half* __restrict__ out_nhwc,
    int w, int h, int grid_x, int grid_y, int swizzle_log2
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    int tile_x, tile_y;
    if (!swizzle_cta_2d(grid_x, grid_y, swizzle_log2, tile_x, tile_y)) return;

    __shared__ alignas(128) __half s_in[IN_H][IN_W][IN_STRIDE];
    __shared__ union {
        alignas(128) __half w[2][C][C];
        alignas(128) __half acc[TILE_H * TILE_W * C];
    } s_work;
    __shared__ alignas(16) __half s_b2[C];
    __shared__ alignas(16) __half s_bg[C];
    __shared__ alignas(8) uint64_t mbar[2];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int bx = tile_x * TILE_W;
    const int by = tile_y * TILE_H;

    if (tid == 0) {
        mbar_init(&mbar[0], 1);
        mbar_init(&mbar[1], 1);
    }
    if (tid < C) {
        s_b2[tid] = b2[tid];
        if constexpr (GATE_KIND != 0) s_bg[tid] = bg[tid];
    }
    __syncthreads();

    uint32_t phase[2] = {0, 0};
    if (tid == 0) tma_load_2k(&s_work.w[0][0][0], w2_kio, &mbar[0]);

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
            cp_async16(&s_in[sy][sx][c8], h_nhwc + (static_cast<size_t>(gy) * w + gx) * C + c8);
        } else {
            *reinterpret_cast<uint4*>(&s_in[sy][sx][c8]) = zero4;
        }
    }
    cp_async_commit();
    cp_async_wait_all();
    mbar_wait_parity(&mbar[0], phase[0]);
    phase[0] ^= 1;
    __syncthreads();

    const int ry0 = warp_id * 2;
    const int ry1 = ry0 + 1;
    const int a_row = lane & 15;
    const int a_col = (lane >> 4) << 3;
    const int b_row = lane & 15;
    const int b_col = (lane >> 4) << 3;

    uint32_t acc[2][4][2] = {};

    #pragma unroll
    for (int kp = 0; kp < 9; ++kp) {
        const int ky = kp / 3;
        const int kx = kp - ky * 3;
        const int cur = kp & 1;
        const int nxt = cur ^ 1;

        if (kp + 1 < 9 && tid == 0) {
            tma_load_2k(&s_work.w[nxt][0][0], w2_kio + (kp + 1) * C * C, &mbar[nxt]);
        }

        uint32_t a0[2][4], a1[2][4];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int sy = (r == 0 ? ry0 : ry1) + ky;
            ldmatrix_x4(a0[r], &s_in[sy][kx + a_row][a_col]);
            ldmatrix_x4(a1[r], &s_in[sy][kx + a_row][16 + a_col]);
        }

        uint32_t b_k0_p0[4], b_k0_p1[4], b_k1_p0[4], b_k1_p1[4];
        ldmatrix_x4_trans(b_k0_p0, &s_work.w[cur][b_row][b_col]);
        ldmatrix_x4_trans(b_k0_p1, &s_work.w[cur][b_row][16 + b_col]);
        ldmatrix_x4_trans(b_k1_p0, &s_work.w[cur][16 + b_row][b_col]);
        ldmatrix_x4_trans(b_k1_p1, &s_work.w[cur][16 + b_row][16 + b_col]);

        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            mma_m16n8k16_f16(acc[r][0], a0[r], b_k0_p0[0], b_k0_p0[1], acc[r][0]);
            mma_m16n8k16_f16(acc[r][1], a0[r], b_k0_p0[2], b_k0_p0[3], acc[r][1]);
            mma_m16n8k16_f16(acc[r][2], a0[r], b_k0_p1[0], b_k0_p1[1], acc[r][2]);
            mma_m16n8k16_f16(acc[r][3], a0[r], b_k0_p1[2], b_k0_p1[3], acc[r][3]);

            mma_m16n8k16_f16(acc[r][0], a1[r], b_k1_p0[0], b_k1_p0[1], acc[r][0]);
            mma_m16n8k16_f16(acc[r][1], a1[r], b_k1_p0[2], b_k1_p0[3], acc[r][1]);
            mma_m16n8k16_f16(acc[r][2], a1[r], b_k1_p1[0], b_k1_p1[1], acc[r][2]);
            mma_m16n8k16_f16(acc[r][3], a1[r], b_k1_p1[2], b_k1_p1[3], acc[r][3]);
        }

        if (kp + 1 < 9) {
            mbar_wait_parity(&mbar[nxt], phase[nxt]);
            phase[nxt] ^= 1;
            __syncthreads();
        }
    }

    const int st_row = lane & 15;
    const int st_col = (lane >> 4) << 3;
    if constexpr (GATE_KIND == 0) {
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int ly = (r == 0 ? ry0 : ry1);
            stmatrix_x4(&s_work.acc[(ly * TILE_W + st_row) * C + st_col],
                        acc[r][0][0], acc[r][0][1], acc[r][1][0], acc[r][1][1]);
            stmatrix_x4(&s_work.acc[(ly * TILE_W + st_row) * C + 16 + st_col],
                        acc[r][2][0], acc[r][2][1], acc[r][3][0], acc[r][3][1]);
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
                const size_t offset = (static_cast<size_t>(gy) * w + gx) * C + c8;
                const uint4 xv = *reinterpret_cast<const uint4*>(x_nhwc + offset);
                const uint4 rv = *reinterpret_cast<const uint4*>(s_work.acc + (i << 3));
                const __half2* xh = reinterpret_cast<const __half2*>(&xv);
                const __half2* rh = reinterpret_cast<const __half2*>(&rv);
                const __half2* bh = reinterpret_cast<const __half2*>(&s_b2[c8]);
                uint4 packed;
                __half2* oh = reinterpret_cast<__half2*>(&packed);
                #pragma unroll
                for (int j = 0; j < 4; ++j) oh[j] = __hadd2(xh[j], __hadd2(rh[j], bh[j]));
                *reinterpret_cast<uint4*>(out_nhwc + offset) = packed;
            }
        }
    } else {
        const int group = lane >> 2;
        const int tig = lane & 3;
        const int c_off0 = tig * 2;
        const __half2 bv0 = *reinterpret_cast<const __half2*>(&s_b2[c_off0 + 0]);
        const __half2 bv1 = *reinterpret_cast<const __half2*>(&s_b2[c_off0 + 8]);
        const __half2 bv2 = *reinterpret_cast<const __half2*>(&s_b2[c_off0 + 16]);
        const __half2 bv3 = *reinterpret_cast<const __half2*>(&s_b2[c_off0 + 24]);

        __syncthreads();
        if (tid == 0) tma_load_2k(&s_work.w[0][0][0], wg_io, &mbar[0]);

        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int ly = (r == 0 ? ry0 : ry1);
            __half2* d0 = reinterpret_cast<__half2*>(&s_in[ly][group][c_off0]);
            d0[0] = __hadd2(*reinterpret_cast<const __half2*>(&acc[r][0][0]), bv0);
            d0[4] = __hadd2(*reinterpret_cast<const __half2*>(&acc[r][1][0]), bv1);
            d0[8] = __hadd2(*reinterpret_cast<const __half2*>(&acc[r][2][0]), bv2);
            d0[12] = __hadd2(*reinterpret_cast<const __half2*>(&acc[r][3][0]), bv3);

            __half2* d1 = reinterpret_cast<__half2*>(&s_in[ly][group + 8][c_off0]);
            d1[0] = __hadd2(*reinterpret_cast<const __half2*>(&acc[r][0][1]), bv0);
            d1[4] = __hadd2(*reinterpret_cast<const __half2*>(&acc[r][1][1]), bv1);
            d1[8] = __hadd2(*reinterpret_cast<const __half2*>(&acc[r][2][1]), bv2);
            d1[12] = __hadd2(*reinterpret_cast<const __half2*>(&acc[r][3][1]), bv3);
        }
        mbar_wait_parity(&mbar[0], phase[0]);
        phase[0] ^= 1;
        __syncthreads();

        uint32_t gacc[2][4][2] = {};
        uint32_t b_k0_p0[4], b_k0_p1[4], b_k1_p0[4], b_k1_p1[4];
        ldmatrix_x4_trans(b_k0_p0, &s_work.w[0][b_row][b_col]);
        ldmatrix_x4_trans(b_k0_p1, &s_work.w[0][b_row][16 + b_col]);
        ldmatrix_x4_trans(b_k1_p0, &s_work.w[0][16 + b_row][b_col]);
        ldmatrix_x4_trans(b_k1_p1, &s_work.w[0][16 + b_row][16 + b_col]);

        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int sy = (r == 0 ? ry0 : ry1);
            uint32_t a0[4], a1[4];
            ldmatrix_x4(a0, &s_in[sy][a_row][a_col]);
            ldmatrix_x4(a1, &s_in[sy][a_row][16 + a_col]);

            mma_m16n8k16_f16(gacc[r][0], a0, b_k0_p0[0], b_k0_p0[1], gacc[r][0]);
            mma_m16n8k16_f16(gacc[r][1], a0, b_k0_p0[2], b_k0_p0[3], gacc[r][1]);
            mma_m16n8k16_f16(gacc[r][2], a0, b_k0_p1[0], b_k0_p1[1], gacc[r][2]);
            mma_m16n8k16_f16(gacc[r][3], a0, b_k0_p1[2], b_k0_p1[3], gacc[r][3]);

            mma_m16n8k16_f16(gacc[r][0], a1, b_k1_p0[0], b_k1_p0[1], gacc[r][0]);
            mma_m16n8k16_f16(gacc[r][1], a1, b_k1_p0[2], b_k1_p0[3], gacc[r][1]);
            mma_m16n8k16_f16(gacc[r][2], a1, b_k1_p1[0], b_k1_p1[1], gacc[r][2]);
            mma_m16n8k16_f16(gacc[r][3], a1, b_k1_p1[2], b_k1_p1[3], gacc[r][3]);
        }
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int ly = (r == 0 ? ry0 : ry1);
            stmatrix_x4(&s_work.acc[(ly * TILE_W + st_row) * C + st_col],
                        gacc[r][0][0], gacc[r][0][1], gacc[r][1][0], gacc[r][1][1]);
            stmatrix_x4(&s_work.acc[(ly * TILE_W + st_row) * C + 16 + st_col],
                        gacc[r][2][0], gacc[r][2][1], gacc[r][3][0], gacc[r][3][1]);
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
                const size_t offset = (static_cast<size_t>(gy) * w + gx) * C + c8;
                const uint4 xv = *reinterpret_cast<const uint4*>(x_nhwc + offset);
                const uint4 rv = *reinterpret_cast<const uint4*>(&s_in[ly][lx][c8]);
                const uint4 gv = *reinterpret_cast<const uint4*>(s_work.acc + (i << 3));
                const __half2* xh = reinterpret_cast<const __half2*>(&xv);
                const __half2* rh = reinterpret_cast<const __half2*>(&rv);
                const __half2* gh = reinterpret_cast<const __half2*>(&gv);
                const __half2* bh = reinterpret_cast<const __half2*>(&s_bg[c8]);
                uint4 packed;
                __half2* oh = reinterpret_cast<__half2*>(&packed);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __half22float2(xh[j]);
                    float2 rf = __half22float2(rh[j]);
                    float2 gf = __half22float2(gh[j]);
                    float2 bf = __half22float2(bh[j]);
                    float p0 = gf.x + bf.x;
                    float p1 = gf.y + bf.y;
                    if constexpr (GATE_KIND == 2) {
                        p0 = 0.5f * fast_tanh(p0);
                        p1 = 0.5f * fast_tanh(p1);
                    }
                    oh[j] = __floats2half2_rn((xf.x + rf.x) * (1.0f + p0),
                                              (xf.y + rf.y) * (1.0f + p1));
                }
                *reinterpret_cast<uint4*>(out_nhwc + offset) = packed;
            }
        }
    }
#endif
}

// ===========================================================================
// Variant 6: Opt-in FP8 e4m3 QMMA (Ada sm_89 & Consumer Blackwell sm_120)
// - Native QMMA.16832.F16.E4M3.E4M3 completes all C=32 channels in 1 MMA/N-tile.
// - Pre-transposed [k, O, I] weights enable direct 32-bit LDS.32 operand B loads.
// - Per-CTA-tile dynamic activation scale + per-output-channel weight scale
//   fused in the coalesced uint4 epilogue (~39.4 dB vs FP16; opt-in only).
// ===========================================================================
__global__ void quantize_weights_fp8_kernel(
    const __half* __restrict__ w_kio,  // [k_count, 32, 32]
    uint8_t* __restrict__ w_fp8_koi,   // [k_count, 32, 32] transposed [k, O, I]
    float* __restrict__ w_scale,       // [32] per output channel
    int k_count
) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= C) return;
    float amax = 0.0f;
    for (int k = 0; k < k_count; ++k) {
        const __half* wk = w_kio + k * C * C;
        for (int i = 0; i < C; ++i) {
            amax = fmaxf(amax, fabsf(__half2float(wk[i * C + o])));
        }
    }
    const float sc = fmaxf(amax, 1e-6f) / 448.0f;
    const float inv = 1.0f / sc;
    w_scale[o] = sc;
    for (int k = 0; k < k_count; ++k) {
        const __half* wk = w_kio + k * C * C;
        uint8_t* dst = w_fp8_koi + k * C * C + o * C;
        for (int i = 0; i < C; ++i) {
            const float v = __half2float(wk[i * C + o]) * inv;
            __nv_fp8_e4m3 q(fminf(fmaxf(v, -448.0f), 448.0f));
            dst[i] = *reinterpret_cast<const uint8_t*>(&q);
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890

__device__ __forceinline__ void mma_m16n8k32_e4m3_f16(
    uint32_t d[2], const uint32_t a[4], uint32_t b0, uint32_t b1, const uint32_t c[2]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
        : "=r"(d[0]), "=r"(d[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1),
          "r"(c[0]), "r"(c[1])
    );
}

#endif

__global__ void __launch_bounds__(128, 3) conv3x3_c32_relu_fp8_qmma_kernel(
    const __half* __restrict__ in_nhwc,
    const uint8_t* __restrict__ w_fp8_koi,
    const float* __restrict__ w_scale,
    const __half* __restrict__ bias,
    __half* __restrict__ out_nhwc,
    int w, int h, int grid_x, int grid_y, int swizzle_log2
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    int tile_x, tile_y;
    if (!swizzle_cta_2d(grid_x, grid_y, swizzle_log2, tile_x, tile_y)) return;

    __shared__ alignas(16) __half s_in_f16[IN_H][IN_W][C];     // 11,520 B
    __shared__ alignas(16) uint8_t s_in_q[IN_H][IN_W][C];      // 5,760 B
    __shared__ union {
        alignas(16) uint8_t w[2][C][C];                        // 2,048 B
        alignas(16) __half acc[TILE_H * TILE_W * C];           // 8,192 B
    } s_work;
    __shared__ alignas(16) __half s_b[C];
    __shared__ float s_wsc[C];
    __shared__ float s_warp_max[4];
    __shared__ float s_act_sc;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int bx = tile_x * TILE_W;
    const int by = tile_y * TILE_H;

    if (tid < C) {
        s_b[tid] = bias[tid];
        s_wsc[tid] = w_scale[tid];
    }
    if (tid < 64) {
        // 1024 B = 64 * 16 B
        cp_async16_ca(&s_work.w[0][0][0] + tid * 16, w_fp8_koi + tid * 16);
    }

    const int in_vecs = IN_H * IN_W * (C / 8);
    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    float local_max = 0.0f;
    for (int i = tid; i < in_vecs; i += 128) {
        const int pix = i >> 2;
        const int c8 = (i & 3) << 3;
        const int sy = pix / IN_W;
        const int sx = pix % IN_W;
        const int gy = by + sy - 1;
        const int gx = bx + sx - 1;
        uint4 v = zero4;
        if (gx >= 0 && gx < w && gy >= 0 && gy < h) {
            v = __ldg(reinterpret_cast<const uint4*>(in_nhwc + (static_cast<size_t>(gy) * w + gx) * C + c8));
            const __half2* h2 = reinterpret_cast<const __half2*>(&v);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __half22float2(h2[j]);
                local_max = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
        *reinterpret_cast<uint4*>(&s_in_f16[sy][sx][c8]) = v;
    }
    cp_async_commit();
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, off));
    }
    if (lane == 0) s_warp_max[warp_id] = local_max;
    __syncthreads();
    if (tid == 0) {
        float m = fmaxf(fmaxf(s_warp_max[0], s_warp_max[1]), fmaxf(s_warp_max[2], s_warp_max[3]));
        s_act_sc = fmaxf(m, 1e-6f) / 448.0f;
    }
    __syncthreads();

    const float act_sc = s_act_sc;
    const float inv_act = 1.0f / act_sc;
    for (int i = tid; i < in_vecs; i += 128) {
        const int pix = i >> 2;
        const int c8 = (i & 3) << 3;
        const int sy = pix / IN_W;
        const int sx = pix % IN_W;
        const uint4 v = *reinterpret_cast<const uint4*>(&s_in_f16[sy][sx][c8]);
        const __half2* h2 = reinterpret_cast<const __half2*>(&v);
        uint8_t q8[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(h2[j]);
            __nv_fp8_e4m3 q0(fminf(fmaxf(f.x * inv_act, -448.0f), 448.0f));
            __nv_fp8_e4m3 q1(fminf(fmaxf(f.y * inv_act, -448.0f), 448.0f));
            q8[j * 2 + 0] = *reinterpret_cast<const uint8_t*>(&q0);
            q8[j * 2 + 1] = *reinterpret_cast<const uint8_t*>(&q1);
        }
        *reinterpret_cast<uint2*>(&s_in_q[sy][sx][c8]) = *reinterpret_cast<const uint2*>(q8);
    }
    cp_async_wait_all();
    __syncthreads();

    const int ry0 = warp_id * 2;
    const int ry1 = ry0 + 1;
    const int a_row = lane & 15;
    const int a_col_b = (lane >> 4) * 16;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int b_k0 = tig * 4;

    uint32_t acc[2][4][2] = {};

    #pragma unroll
    for (int kp = 0; kp < 9; ++kp) {
        const int ky = kp / 3;
        const int kx = kp - ky * 3;
        const int cur = kp & 1;
        const int nxt = cur ^ 1;

        if (kp + 1 < 9) {
            if (tid < 64) {
                cp_async16_ca(&s_work.w[nxt][0][0] + tid * 16, w_fp8_koi + (kp + 1) * C * C + tid * 16);
            }
            cp_async_commit();
        }

        uint32_t a[2][4];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int sy = (r == 0 ? ry0 : ry1) + ky;
            ldmatrix_x4(a[r], &s_in_q[sy][kx + a_row][a_col_b]);
        }

        uint32_t b0[4], b1[4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            b0[nt] = *reinterpret_cast<const uint32_t*>(&s_work.w[cur][nt * 8 + group][b_k0]);
            b1[nt] = *reinterpret_cast<const uint32_t*>(&s_work.w[cur][nt * 8 + group][16 + b_k0]);
        }

        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                mma_m16n8k32_e4m3_f16(acc[r][nt], a[r], b0[nt], b1[nt], acc[r][nt]);
            }
        }

        if (kp + 1 < 9) {
            cp_async_wait_all();
            __syncthreads();
        }
    }
    __syncthreads();

    const int c_off0 = tig * 2;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int ly = (r == 0 ? ry0 : ry1);
        __half2* d0 = reinterpret_cast<__half2*>(&s_work.acc[(ly * TILE_W + group) * C + c_off0]);
        __half2* d1 = reinterpret_cast<__half2*>(&s_work.acc[(ly * TILE_W + group + 8) * C + c_off0]);
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            d0[nt * 4] = *reinterpret_cast<const __half2*>(&acc[r][nt][0]);
            d1[nt * 4] = *reinterpret_cast<const __half2*>(&acc[r][nt][1]);
        }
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
            const uint4 av = *reinterpret_cast<const uint4*>(s_work.acc + (i << 3));
            const __half2* ah2 = reinterpret_cast<const __half2*>(&av);
            const __half2* bh2 = reinterpret_cast<const __half2*>(&s_b[c8]);
            uint4 packed;
            __half2* oh2 = reinterpret_cast<__half2*>(&packed);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 af = __half22float2(ah2[j]);
                float2 bf = __half22float2(bh2[j]);
                float v0 = fmaxf(af.x * (act_sc * s_wsc[c8 + j * 2 + 0]) + bf.x, 0.0f);
                float v1 = fmaxf(af.y * (act_sc * s_wsc[c8 + j * 2 + 1]) + bf.y, 0.0f);
                oh2[j] = __floats2half2_rn(v0, v1);
            }
            *reinterpret_cast<uint4*>(out_nhwc + (static_cast<size_t>(gy) * w + gx) * C + c8) = packed;
        }
    }
#endif
}

template <int GATE_KIND>
__global__ void __launch_bounds__(128, 3) conv3x3_c32_res_gate_fp8_qmma_kernel(
    const __half* __restrict__ x_nhwc,
    const __half* __restrict__ h_nhwc,
    const uint8_t* __restrict__ w2_fp8_koi,
    const float* __restrict__ w2_scale,
    const __half* __restrict__ b2,
    const uint8_t* __restrict__ wg_fp8_oi,
    const float* __restrict__ wg_scale,
    const __half* __restrict__ bg,
    __half* __restrict__ out_nhwc,
    int w, int h, int grid_x, int grid_y, int swizzle_log2
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    int tile_x, tile_y;
    if (!swizzle_cta_2d(grid_x, grid_y, swizzle_log2, tile_x, tile_y)) return;

    __shared__ alignas(16) __half s_in_f16[IN_H][IN_W][C];
    __shared__ alignas(16) uint8_t s_in_q[IN_H][IN_W][C];
    __shared__ union {
        alignas(16) uint8_t w[2][C][C];
        alignas(16) __half acc[TILE_H * TILE_W * C];
    } s_work;
    __shared__ alignas(16) __half s_b2[C];
    __shared__ alignas(16) __half s_bg[C];
    __shared__ float s_w2sc[C];
    __shared__ float s_wgsc[C];
    __shared__ float s_warp_max[4];
    __shared__ float s_act_sc;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int bx = tile_x * TILE_W;
    const int by = tile_y * TILE_H;

    if (tid < C) {
        s_b2[tid] = b2[tid];
        s_w2sc[tid] = w2_scale[tid];
        if constexpr (GATE_KIND != 0) {
            s_bg[tid] = bg[tid];
            s_wgsc[tid] = wg_scale[tid];
        }
    }
    if (tid < 64) {
        cp_async16_ca(&s_work.w[0][0][0] + tid * 16, w2_fp8_koi + tid * 16);
    }

    const int in_vecs = IN_H * IN_W * (C / 8);
    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    float local_max = 0.0f;
    for (int i = tid; i < in_vecs; i += 128) {
        const int pix = i >> 2;
        const int c8 = (i & 3) << 3;
        const int sy = pix / IN_W;
        const int sx = pix % IN_W;
        const int gy = by + sy - 1;
        const int gx = bx + sx - 1;
        uint4 v = zero4;
        if (gx >= 0 && gx < w && gy >= 0 && gy < h) {
            v = __ldg(reinterpret_cast<const uint4*>(h_nhwc + (static_cast<size_t>(gy) * w + gx) * C + c8));
            const __half2* h2 = reinterpret_cast<const __half2*>(&v);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __half22float2(h2[j]);
                local_max = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
        *reinterpret_cast<uint4*>(&s_in_f16[sy][sx][c8]) = v;
    }
    cp_async_commit();
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, off));
    }
    if (lane == 0) s_warp_max[warp_id] = local_max;
    __syncthreads();
    if (tid == 0) {
        float m = fmaxf(fmaxf(s_warp_max[0], s_warp_max[1]), fmaxf(s_warp_max[2], s_warp_max[3]));
        s_act_sc = fmaxf(m, 1e-6f) / 448.0f;
    }
    __syncthreads();

    const float act_sc = s_act_sc;
    const float inv_act = 1.0f / act_sc;
    for (int i = tid; i < in_vecs; i += 128) {
        const int pix = i >> 2;
        const int c8 = (i & 3) << 3;
        const int sy = pix / IN_W;
        const int sx = pix % IN_W;
        const uint4 v = *reinterpret_cast<const uint4*>(&s_in_f16[sy][sx][c8]);
        const __half2* h2 = reinterpret_cast<const __half2*>(&v);
        uint8_t q8[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(h2[j]);
            __nv_fp8_e4m3 q0(fminf(fmaxf(f.x * inv_act, -448.0f), 448.0f));
            __nv_fp8_e4m3 q1(fminf(fmaxf(f.y * inv_act, -448.0f), 448.0f));
            q8[j * 2 + 0] = *reinterpret_cast<const uint8_t*>(&q0);
            q8[j * 2 + 1] = *reinterpret_cast<const uint8_t*>(&q1);
        }
        *reinterpret_cast<uint2*>(&s_in_q[sy][sx][c8]) = *reinterpret_cast<const uint2*>(q8);
    }
    cp_async_wait_all();
    __syncthreads();

    const int ry0 = warp_id * 2;
    const int ry1 = ry0 + 1;
    const int a_row = lane & 15;
    const int a_col_b = (lane >> 4) * 16;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int b_k0 = tig * 4;

    uint32_t acc[2][4][2] = {};

    #pragma unroll
    for (int kp = 0; kp < 9; ++kp) {
        const int ky = kp / 3;
        const int kx = kp - ky * 3;
        const int cur = kp & 1;
        const int nxt = cur ^ 1;

        if (kp + 1 < 9) {
            if (tid < 64) {
                cp_async16_ca(&s_work.w[nxt][0][0] + tid * 16, w2_fp8_koi + (kp + 1) * C * C + tid * 16);
            }
            cp_async_commit();
        }

        uint32_t a[2][4];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int sy = (r == 0 ? ry0 : ry1) + ky;
            ldmatrix_x4(a[r], &s_in_q[sy][kx + a_row][a_col_b]);
        }

        uint32_t b0[4], b1[4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            b0[nt] = *reinterpret_cast<const uint32_t*>(&s_work.w[cur][nt * 8 + group][b_k0]);
            b1[nt] = *reinterpret_cast<const uint32_t*>(&s_work.w[cur][nt * 8 + group][16 + b_k0]);
        }

        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                mma_m16n8k32_e4m3_f16(acc[r][nt], a[r], b0[nt], b1[nt], acc[r][nt]);
            }
        }

        if (kp + 1 < 9) {
            cp_async_wait_all();
            __syncthreads();
        }
    }
    __syncthreads();

    const int c_off0 = tig * 2;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int ly = (r == 0 ? ry0 : ry1);
        __half2* d0 = reinterpret_cast<__half2*>(&s_work.acc[(ly * TILE_W + group) * C + c_off0]);
        __half2* d1 = reinterpret_cast<__half2*>(&s_work.acc[(ly * TILE_W + group + 8) * C + c_off0]);
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            d0[nt * 4] = *reinterpret_cast<const __half2*>(&acc[r][nt][0]);
            d1[nt * 4] = *reinterpret_cast<const __half2*>(&acc[r][nt][1]);
        }
    }
    __syncthreads();

    if constexpr (GATE_KIND == 0) {
        #pragma unroll
        for (int i = tid; i < (TILE_H * TILE_W * C) / 8; i += 128) {
            const int pix = i >> 2;
            const int c8 = (i & 3) << 3;
            const int ly = pix / TILE_W;
            const int lx = pix % TILE_W;
            const int gy = by + ly;
            const int gx = bx + lx;
            if (gx < w && gy < h) {
                const size_t offset = (static_cast<size_t>(gy) * w + gx) * C + c8;
                const uint4 xv = *reinterpret_cast<const uint4*>(x_nhwc + offset);
                const uint4 rv = *reinterpret_cast<const uint4*>(s_work.acc + (i << 3));
                const __half2* xh = reinterpret_cast<const __half2*>(&xv);
                const __half2* rh = reinterpret_cast<const __half2*>(&rv);
                const __half2* bh = reinterpret_cast<const __half2*>(&s_b2[c8]);
                uint4 packed;
                __half2* oh = reinterpret_cast<__half2*>(&packed);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __half22float2(xh[j]);
                    float2 rf = __half22float2(rh[j]);
                    float2 bf = __half22float2(bh[j]);
                    oh[j] = __floats2half2_rn(
                        xf.x + rf.x * (act_sc * s_w2sc[c8 + j * 2 + 0]) + bf.x,
                        xf.y + rf.y * (act_sc * s_w2sc[c8 + j * 2 + 1]) + bf.y
                    );
                }
                *reinterpret_cast<uint4*>(out_nhwc + offset) = packed;
            }
        }
    } else {
        // Store rescaled r into s_in_f16[0..7][0..15][0..31] and compute r amax for gate FP8.
        float r_max = 0.0f;
        #pragma unroll
        for (int i = tid; i < (TILE_H * TILE_W * C) / 8; i += 128) {
            const int pix = i >> 2;
            const int c8 = (i & 3) << 3;
            const int ly = pix / TILE_W;
            const int lx = pix % TILE_W;
            const uint4 rv = *reinterpret_cast<const uint4*>(s_work.acc + (i << 3));
            const __half2* rh = reinterpret_cast<const __half2*>(&rv);
            const __half2* bh = reinterpret_cast<const __half2*>(&s_b2[c8]);
            uint4 packed;
            __half2* oh = reinterpret_cast<__half2*>(&packed);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 rf = __half22float2(rh[j]);
                float2 bf = __half22float2(bh[j]);
                float r0 = rf.x * (act_sc * s_w2sc[c8 + j * 2 + 0]) + bf.x;
                float r1 = rf.y * (act_sc * s_w2sc[c8 + j * 2 + 1]) + bf.y;
                r_max = fmaxf(r_max, fmaxf(fabsf(r0), fabsf(r1)));
                oh[j] = __floats2half2_rn(r0, r1);
            }
            *reinterpret_cast<uint4*>(&s_in_f16[ly][lx][c8]) = packed;
        }
        if (tid < 64) {
            cp_async16_ca(&s_work.w[0][0][0] + tid * 16, wg_fp8_oi + tid * 16);
        }
        cp_async_commit();
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            r_max = fmaxf(r_max, __shfl_xor_sync(0xffffffff, r_max, off));
        }
        if (lane == 0) s_warp_max[warp_id] = r_max;
        __syncthreads();
        if (tid == 0) {
            float m = fmaxf(fmaxf(s_warp_max[0], s_warp_max[1]), fmaxf(s_warp_max[2], s_warp_max[3]));
            s_act_sc = fmaxf(m, 1e-6f) / 448.0f;
        }
        __syncthreads();

        const float g_act_sc = s_act_sc;
        const float g_inv = 1.0f / g_act_sc;
        #pragma unroll
        for (int i = tid; i < (TILE_H * TILE_W * C) / 8; i += 128) {
            const int pix = i >> 2;
            const int c8 = (i & 3) << 3;
            const int ly = pix / TILE_W;
            const int lx = pix % TILE_W;
            const uint4 rv = *reinterpret_cast<const uint4*>(&s_in_f16[ly][lx][c8]);
            const __half2* rh = reinterpret_cast<const __half2*>(&rv);
            uint8_t q8[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 rf = __half22float2(rh[j]);
                __nv_fp8_e4m3 q0(fminf(fmaxf(rf.x * g_inv, -448.0f), 448.0f));
                __nv_fp8_e4m3 q1(fminf(fmaxf(rf.y * g_inv, -448.0f), 448.0f));
                q8[j * 2 + 0] = *reinterpret_cast<const uint8_t*>(&q0);
                q8[j * 2 + 1] = *reinterpret_cast<const uint8_t*>(&q1);
            }
            *reinterpret_cast<uint2*>(&s_in_q[ly][lx][c8]) = *reinterpret_cast<const uint2*>(q8);
        }
        cp_async_wait_all();
        __syncthreads();

        uint32_t gacc[2][4][2] = {};
        uint32_t b0[4], b1[4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            b0[nt] = *reinterpret_cast<const uint32_t*>(&s_work.w[0][nt * 8 + group][b_k0]);
            b1[nt] = *reinterpret_cast<const uint32_t*>(&s_work.w[0][nt * 8 + group][16 + b_k0]);
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int sy = (r == 0 ? ry0 : ry1);
            uint32_t a[4];
            ldmatrix_x4(a, &s_in_q[sy][a_row][a_col_b]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                mma_m16n8k32_e4m3_f16(gacc[r][nt], a, b0[nt], b1[nt], gacc[r][nt]);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int ly = (r == 0 ? ry0 : ry1);
            __half2* d0 = reinterpret_cast<__half2*>(&s_work.acc[(ly * TILE_W + group) * C + c_off0]);
            __half2* d1 = reinterpret_cast<__half2*>(&s_work.acc[(ly * TILE_W + group + 8) * C + c_off0]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                d0[nt * 4] = *reinterpret_cast<const __half2*>(&gacc[r][nt][0]);
                d1[nt * 4] = *reinterpret_cast<const __half2*>(&gacc[r][nt][1]);
            }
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
                const size_t offset = (static_cast<size_t>(gy) * w + gx) * C + c8;
                const uint4 xv = *reinterpret_cast<const uint4*>(x_nhwc + offset);
                const uint4 rv = *reinterpret_cast<const uint4*>(&s_in_f16[ly][lx][c8]);
                const uint4 gv = *reinterpret_cast<const uint4*>(s_work.acc + (i << 3));
                const __half2* xh = reinterpret_cast<const __half2*>(&xv);
                const __half2* rh = reinterpret_cast<const __half2*>(&rv);
                const __half2* gh = reinterpret_cast<const __half2*>(&gv);
                const __half2* bh = reinterpret_cast<const __half2*>(&s_bg[c8]);
                uint4 packed;
                __half2* oh = reinterpret_cast<__half2*>(&packed);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __half22float2(xh[j]);
                    float2 rf = __half22float2(rh[j]);
                    float2 gf = __half22float2(gh[j]);
                    float2 bf = __half22float2(bh[j]);
                    float p0 = gf.x * (g_act_sc * s_wgsc[c8 + j * 2 + 0]) + bf.x;
                    float p1 = gf.y * (g_act_sc * s_wgsc[c8 + j * 2 + 1]) + bf.y;
                    if constexpr (GATE_KIND == 2) {
                        p0 = 0.5f * fast_tanh(p0);
                        p1 = 0.5f * fast_tanh(p1);
                    }
                    oh[j] = __floats2half2_rn((xf.x + rf.x) * (1.0f + p0),
                                              (xf.y + rf.y) * (1.0f + p1));
                }
                *reinterpret_cast<uint4*>(out_nhwc + offset) = packed;
            }
        }
    }
#endif
}

inline void ensure_block_attrs() {
    static bool done = false;
    if (done) return;
    auto set_c = [](auto fn) {
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    };
    set_c(conv3x3_c32_relu_turing_kernel);
    set_c(conv3x3_c32_res_gate_turing_kernel<0>);
    set_c(conv3x3_c32_res_gate_turing_kernel<1>);
    set_c(conv3x3_c32_res_gate_turing_kernel<2>);
    set_c(conv3x3_c32_relu_v5_kernel);
    set_c(conv3x3_c32_res_gate_v5_kernel<0>);
    set_c(conv3x3_c32_res_gate_v5_kernel<1>);
    set_c(conv3x3_c32_res_gate_v5_kernel<2>);
    set_c(conv3x3_c32_relu_mma_v7_kernel);
    set_c(conv3x3_c32_res_gate_mma_v7_kernel<0>);
    set_c(conv3x3_c32_res_gate_mma_v7_kernel<1>);
    set_c(conv3x3_c32_res_gate_mma_v7_kernel<2>);
    set_c(conv3x3_c32_relu_mma_v8_16x16_kernel);
    set_c(conv3x3_c32_res_gate_mma_v8_16x16_kernel<0>);
    set_c(conv3x3_c32_res_gate_mma_v8_16x16_kernel<1>);
    set_c(conv3x3_c32_res_gate_mma_v8_16x16_kernel<2>);
    set_c(conv3x3_c32_relu_bw_tma_v9_kernel);
    set_c(conv3x3_c32_res_gate_bw_tma_v9_kernel<0>);
    set_c(conv3x3_c32_res_gate_bw_tma_v9_kernel<1>);
    set_c(conv3x3_c32_res_gate_bw_tma_v9_kernel<2>);
    set_c(conv3x3_c32_relu_fp8_qmma_kernel);
    set_c(conv3x3_c32_res_gate_fp8_qmma_kernel<0>);
    set_c(conv3x3_c32_res_gate_fp8_qmma_kernel<1>);
    set_c(conv3x3_c32_res_gate_fp8_qmma_kernel<2>);
    done = true;
}

}  // namespace

void launch_quantize_weights_fp8(
    const __half* w_kio, uint8_t* w_fp8_koi, float* w_scale, int k_count, cudaStream_t stream
) {
    quantize_weights_fp8_kernel<<<1, 32, 0, stream>>>(w_kio, w_fp8_koi, w_scale, k_count);
}

void launch_conv3x3_c32_relu(
    const __half* in_nhwc, const __half* w_kio, const __half* bias,
    __half* out_nhwc, int w, int h, cudaStream_t stream,
    KernelVariant variant, int swizzle_log2,
    const uint8_t* w_fp8_koi, const float* w_scale
) {
    ensure_block_attrs();
    const int gx = (w + TILE_W - 1) / TILE_W;
    const int gy = (h + TILE_H - 1) / TILE_H;
    dim3 block(128, 1);
    dim3 grid = (swizzle_log2 > 0) ? dim3(gx * gy, 1) : dim3(gx, gy);

    switch (variant) {
        case KernelVariant::TuringLowSmem:
            conv3x3_c32_relu_turing_kernel<<<grid, block, 0, stream>>>(
                in_nhwc, w_kio, bias, out_nhwc, w, h, gx, gy, swizzle_log2);
            break;
        case KernelVariant::MmaV7:
            conv3x3_c32_relu_mma_v7_kernel<<<grid, block, 0, stream>>>(
                in_nhwc, w_kio, bias, out_nhwc, w, h, gx, gy, swizzle_log2);
            break;
        case KernelVariant::MmaV8Tile16: {
            const int gx8 = (w + T8_W - 1) / T8_W;
            const int gy8 = (h + T8_H - 1) / T8_H;
            dim3 g8 = (swizzle_log2 > 0) ? dim3(gx8 * gy8, 1) : dim3(gx8, gy8);
            conv3x3_c32_relu_mma_v8_16x16_kernel<<<g8, dim3(256, 1), 0, stream>>>(
                in_nhwc, w_kio, bias, out_nhwc, w, h, gx8, gy8, swizzle_log2);
            break;
        }
        case KernelVariant::BlackwellTmaV9:
            conv3x3_c32_relu_bw_tma_v9_kernel<<<grid, block, 0, stream>>>(
                in_nhwc, w_kio, bias, out_nhwc, w, h, gx, gy, swizzle_log2);
            break;
        case KernelVariant::Fp8Qmma:
            conv3x3_c32_relu_fp8_qmma_kernel<<<grid, block, 0, stream>>>(
                in_nhwc, w_fp8_koi, w_scale, bias, out_nhwc, w, h, gx, gy, swizzle_log2);
            break;
        case KernelVariant::WmmaV5:
        case KernelVariant::Auto:
        default:
            conv3x3_c32_relu_v5_kernel<<<grid, block, 0, stream>>>(
                in_nhwc, w_kio, bias, out_nhwc, w, h, gx, gy, swizzle_log2);
            break;
    }
}

void launch_conv3x3_c32_res_gate(
    const __half* x_nhwc, const __half* h_nhwc,
    const __half* w2_kio, const __half* b2,
    const __half* wg_io, const __half* bg,
    GateKind gate_kind, __half* out_nhwc, int w, int h, cudaStream_t stream,
    KernelVariant variant, int swizzle_log2,
    const uint8_t* w2_fp8_koi, const float* w2_scale,
    const uint8_t* wg_fp8_oi, const float* wg_scale
) {
    ensure_block_attrs();
    const int gx = (w + TILE_W - 1) / TILE_W;
    const int gy = (h + TILE_H - 1) / TILE_H;
    dim3 block(128, 1);
    dim3 grid = (swizzle_log2 > 0) ? dim3(gx * gy, 1) : dim3(gx, gy);

    auto launch_gk = [&](auto k0, auto k1, auto k2, dim3 g, dim3 blk, int lgx, int lgy) {
        if (gate_kind == GateKind::Tanh) {
            k2<<<g, blk, 0, stream>>>(x_nhwc, h_nhwc, w2_kio, b2, wg_io, bg, out_nhwc, w, h, lgx, lgy, swizzle_log2);
        } else if (gate_kind == GateKind::Linear) {
            k1<<<g, blk, 0, stream>>>(x_nhwc, h_nhwc, w2_kio, b2, wg_io, bg, out_nhwc, w, h, lgx, lgy, swizzle_log2);
        } else {
            k0<<<g, blk, 0, stream>>>(x_nhwc, h_nhwc, w2_kio, b2, wg_io, bg, out_nhwc, w, h, lgx, lgy, swizzle_log2);
        }
    };

    switch (variant) {
        case KernelVariant::TuringLowSmem:
            launch_gk(conv3x3_c32_res_gate_turing_kernel<0>,
                      conv3x3_c32_res_gate_turing_kernel<1>,
                      conv3x3_c32_res_gate_turing_kernel<2>, grid, block, gx, gy);
            break;
        case KernelVariant::MmaV7:
            launch_gk(conv3x3_c32_res_gate_mma_v7_kernel<0>,
                      conv3x3_c32_res_gate_mma_v7_kernel<1>,
                      conv3x3_c32_res_gate_mma_v7_kernel<2>, grid, block, gx, gy);
            break;
        case KernelVariant::MmaV8Tile16: {
            const int gx8 = (w + T8_W - 1) / T8_W;
            const int gy8 = (h + T8_H - 1) / T8_H;
            dim3 g8 = (swizzle_log2 > 0) ? dim3(gx8 * gy8, 1) : dim3(gx8, gy8);
            launch_gk(conv3x3_c32_res_gate_mma_v8_16x16_kernel<0>,
                      conv3x3_c32_res_gate_mma_v8_16x16_kernel<1>,
                      conv3x3_c32_res_gate_mma_v8_16x16_kernel<2>, g8, dim3(256, 1), gx8, gy8);
            break;
        }
        case KernelVariant::BlackwellTmaV9:
            launch_gk(conv3x3_c32_res_gate_bw_tma_v9_kernel<0>,
                      conv3x3_c32_res_gate_bw_tma_v9_kernel<1>,
                      conv3x3_c32_res_gate_bw_tma_v9_kernel<2>, grid, block, gx, gy);
            break;
        case KernelVariant::Fp8Qmma:
            if (gate_kind == GateKind::Tanh) {
                conv3x3_c32_res_gate_fp8_qmma_kernel<2><<<grid, block, 0, stream>>>(
                    x_nhwc, h_nhwc, w2_fp8_koi, w2_scale, b2, wg_fp8_oi, wg_scale, bg, out_nhwc, w, h, gx, gy, swizzle_log2);
            } else if (gate_kind == GateKind::Linear) {
                conv3x3_c32_res_gate_fp8_qmma_kernel<1><<<grid, block, 0, stream>>>(
                    x_nhwc, h_nhwc, w2_fp8_koi, w2_scale, b2, wg_fp8_oi, wg_scale, bg, out_nhwc, w, h, gx, gy, swizzle_log2);
            } else {
                conv3x3_c32_res_gate_fp8_qmma_kernel<0><<<grid, block, 0, stream>>>(
                    x_nhwc, h_nhwc, w2_fp8_koi, w2_scale, b2, wg_fp8_oi, wg_scale, bg, out_nhwc, w, h, gx, gy, swizzle_log2);
            }
            break;
        case KernelVariant::WmmaV5:
        case KernelVariant::Auto:
        default:
            launch_gk(conv3x3_c32_res_gate_v5_kernel<0>,
                      conv3x3_c32_res_gate_v5_kernel<1>,
                      conv3x3_c32_res_gate_v5_kernel<2>, grid, block, gx, gy);
            break;
    }
}

void launch_mega_block_c32(
    const __half* x_nhwc,
    const __half* w0_kio, const __half* b0,
    const __half* w1_kio, const __half* b1,
    const __half* w2_kio, const __half* b2,
    const __half* wg_io, const __half* bg,
    GateKind gate_kind,
    __half* out_nhwc, int w, int h, cudaStream_t stream
) {
    (void)x_nhwc; (void)w0_kio; (void)b0; (void)w1_kio; (void)b1;
    (void)w2_kio; (void)b2; (void)wg_io; (void)bg; (void)gate_kind;
    (void)out_nhwc; (void)w; (void)h; (void)stream;
}

}  // namespace anires
