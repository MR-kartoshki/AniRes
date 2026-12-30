#include "kernels.hpp"

namespace anires {

namespace {

__global__ void surface_equal_kernel(
    const uint8_t* __restrict__ ay, int a_yp,
    const uint8_t* __restrict__ auv, int a_uvp,
    const uint8_t* __restrict__ py, int p_yp,
    const uint8_t* __restrict__ puv, int p_uvp,
    int row_bytes, int h,
    int* __restrict__ diff_flag
) {
    if (*diff_flag) return;
    const int uv_h = h >> 1;
    const int row = blockIdx.y;
    const uint8_t* ra = nullptr;
    const uint8_t* rp = nullptr;
    if (row < h) {
        ra = ay + static_cast<size_t>(row) * a_yp;
        rp = py + static_cast<size_t>(row) * p_yp;
    } else if (row < h + uv_h) {
        const int uvr = row - h;
        ra = auv + static_cast<size_t>(uvr) * a_uvp;
        rp = puv + static_cast<size_t>(uvr) * p_uvp;
    } else {
        return;
    }

    const int vec_n = row_bytes >> 4;
    const uint4* va = reinterpret_cast<const uint4*>(ra);
    const uint4* vp = reinterpret_cast<const uint4*>(rp);
    bool diff = false;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < vec_n; i += blockDim.x * gridDim.x) {
        const uint4 x = va[i];
        const uint4 y = vp[i];
        if (x.x != y.x || x.y != y.y || x.z != y.z || x.w != y.w) {
            diff = true;
            break;
        }
    }
    for (int i = (vec_n << 4) + blockIdx.x * blockDim.x + threadIdx.x; i < row_bytes; i += blockDim.x * gridDim.x) {
        if (ra[i] != rp[i]) {
            diff = true;
            break;
        }
    }
    if (__syncthreads_or(diff) && threadIdx.x == 0) {
        atomicExch(diff_flag, 1);
    }
}

__global__ void surface_copy_kernel(
    const uint8_t* __restrict__ sy, int s_yp,
    const uint8_t* __restrict__ suv, int s_uvp,
    uint8_t* __restrict__ dy, int d_yp,
    uint8_t* __restrict__ duv, int d_uvp,
    int row_bytes, int h
) {
    const int uv_h = h >> 1;
    const int row = blockIdx.y;
    const uint8_t* rs = nullptr;
    uint8_t* rd = nullptr;
    if (row < h) {
        rs = sy + static_cast<size_t>(row) * s_yp;
        rd = dy + static_cast<size_t>(row) * d_yp;
    } else if (row < h + uv_h) {
        const int uvr = row - h;
        rs = suv + static_cast<size_t>(uvr) * s_uvp;
        rd = duv + static_cast<size_t>(uvr) * d_uvp;
    } else {
        return;
    }
    const int vec_n = row_bytes >> 4;
    const uint4* vs = reinterpret_cast<const uint4*>(rs);
    uint4* vd = reinterpret_cast<uint4*>(rd);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < vec_n; i += blockDim.x * gridDim.x) {
        vd[i] = vs[i];
    }
    for (int i = (vec_n << 4) + blockIdx.x * blockDim.x + threadIdx.x; i < row_bytes; i += blockDim.x * gridDim.x) {
        rd[i] = rs[i];
    }
}

}  // namespace

void launch_surface_equal(
    const FrameDesc& a,
    const uint8_t* prev_y, int prev_y_pitch,
    const uint8_t* prev_uv, int prev_uv_pitch,
    int* diff_flag,
    cudaStream_t stream
) {
    const int row_bytes = a.is_p010 ? (a.width * 2) : a.width;
    const int total_rows = a.height + (a.height >> 1);
    dim3 block(128, 1);
    dim3 grid(1, total_rows);
    surface_equal_kernel<<<grid, block, 0, stream>>>(
        a.y, a.y_pitch, a.uv, a.uv_pitch,
        prev_y, prev_y_pitch, prev_uv, prev_uv_pitch,
        row_bytes, a.height, diff_flag
    );
}

void launch_surface_copy(
    const FrameDesc& src,
    uint8_t* dst_y, int dst_y_pitch,
    uint8_t* dst_uv, int dst_uv_pitch,
    cudaStream_t stream
) {
    const int row_bytes = src.is_p010 ? (src.width * 2) : src.width;
    const int total_rows = src.height + (src.height >> 1);
    dim3 block(128, 1);
    dim3 grid(1, total_rows);
    surface_copy_kernel<<<grid, block, 0, stream>>>(
        src.y, src.y_pitch, src.uv, src.uv_pitch,
        dst_y, dst_y_pitch, dst_uv, dst_uv_pitch,
        row_bytes, src.height
    );
}

namespace {

__device__ __forceinline__ float catmull_rom(float x) {
    const float ax = fabsf(x);
    if (ax < 1.0f) return (1.5f * ax - 2.5f) * ax * ax + 1.0f;
    if (ax < 2.0f) return ((-0.5f * ax + 2.5f) * ax - 4.0f) * ax + 2.0f;
    return 0.0f;
}

__device__ __forceinline__ float read_plane(
    const uint8_t* plane, int pitch, int w, int h, int x, int y,
    int stride_x, int ch, bool is_p010
) {
    x = max(0, min(x, w - 1));
    y = max(0, min(y, h - 1));
    if (is_p010) {
        const uint16_t* row = reinterpret_cast<const uint16_t*>(plane + static_cast<size_t>(y) * pitch);
        return static_cast<float>(row[x * stride_x + ch] >> 6);
    }
    return static_cast<float>(plane[static_cast<size_t>(y) * pitch + x * stride_x + ch]);
}

__device__ __forceinline__ void write_plane(
    uint8_t* plane, int pitch, int x, int y, int stride_x, int ch, float val, bool is_p010
) {
    if (is_p010) {
        uint16_t* row = reinterpret_cast<uint16_t*>(plane + static_cast<size_t>(y) * pitch);
        row[x * stride_x + ch] = static_cast<uint16_t>(min(max(__float2int_rn(val), 0), 1023)) << 6;
    } else {
        plane[static_cast<size_t>(y) * pitch + x * stride_x + ch] =
            static_cast<uint8_t>(min(max(__float2int_rn(val), 0), 255));
    }
}

template <bool IS_P010>
__global__ void surface_resize_bicubic_y_kernel(
    const uint8_t* __restrict__ sy, int s_pitch, int sw, int sh,
    uint8_t* __restrict__ dy, int d_pitch, int dw, int dh
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dw || y >= dh) return;
    const float sx = (static_cast<float>(x) + 0.5f) * (static_cast<float>(sw) / static_cast<float>(dw)) - 0.5f;
    const float sy_f = (static_cast<float>(y) + 0.5f) * (static_cast<float>(sh) / static_cast<float>(dh)) - 0.5f;
    const int ix = static_cast<int>(floorf(sx));
    const int iy = static_cast<int>(floorf(sy_f));
    float wx[4], wy[4];
    float swx = 0.0f, swy = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        wx[i] = catmull_rom(sx - static_cast<float>(ix - 1 + i));
        wy[i] = catmull_rom(sy_f - static_cast<float>(iy - 1 + i));
        swx += wx[i];
        swy += wy[i];
    }
    float acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float row = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            row += wx[i] * read_plane(sy, s_pitch, sw, sh, ix - 1 + i, iy - 1 + j, 1, 0, IS_P010);
        }
        acc += wy[j] * row;
    }
    write_plane(dy, d_pitch, x, y, 1, 0, acc / (swx * swy), IS_P010);
}

template <bool IS_P010>
__global__ void surface_resize_bicubic_uv_kernel(
    const uint8_t* __restrict__ suv, int s_pitch, int sw, int sh,
    uint8_t* __restrict__ duv, int d_pitch, int dw, int dh
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dw || y >= dh) return;
    const float sx = (static_cast<float>(x) + 0.5f) * (static_cast<float>(sw) / static_cast<float>(dw)) - 0.5f;
    const float sy_f = (static_cast<float>(y) + 0.5f) * (static_cast<float>(sh) / static_cast<float>(dh)) - 0.5f;
    const int ix = static_cast<int>(floorf(sx));
    const int iy = static_cast<int>(floorf(sy_f));
    float wx[4], wy[4];
    float swx = 0.0f, swy = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        wx[i] = catmull_rom(sx - static_cast<float>(ix - 1 + i));
        wy[i] = catmull_rom(sy_f - static_cast<float>(iy - 1 + i));
        swx += wx[i];
        swy += wy[i];
    }
    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float r0 = 0.0f, r1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            r0 += wx[i] * read_plane(suv, s_pitch, sw, sh, ix - 1 + i, iy - 1 + j, 2, 0, IS_P010);
            r1 += wx[i] * read_plane(suv, s_pitch, sw, sh, ix - 1 + i, iy - 1 + j, 2, 1, IS_P010);
        }
        acc0 += wy[j] * r0;
        acc1 += wy[j] * r1;
    }
    const float inv = 1.0f / (swx * swy);
    write_plane(duv, d_pitch, x, y, 2, 0, acc0 * inv, IS_P010);
    write_plane(duv, d_pitch, x, y, 2, 1, acc1 * inv, IS_P010);
}

}  // namespace

void launch_surface_resize_bicubic(
    const FrameDesc& src,
    const OutputFrameDesc& dst,
    cudaStream_t stream
) {
    dim3 block(16, 16);
    dim3 gy((dst.width + 15) / 16, (dst.height + 15) / 16);
    const int suv_w = src.width >> 1, suv_h = src.height >> 1;
    const int duv_w = dst.width >> 1, duv_h = dst.height >> 1;
    dim3 guv((duv_w + 15) / 16, (duv_h + 15) / 16);
    if (src.is_p010) {
        surface_resize_bicubic_y_kernel<true><<<gy, block, 0, stream>>>(
            src.y, src.y_pitch, src.width, src.height,
            dst.y, dst.y_pitch, dst.width, dst.height);
        surface_resize_bicubic_uv_kernel<true><<<guv, block, 0, stream>>>(
            src.uv, src.uv_pitch, suv_w, suv_h,
            dst.uv, dst.uv_pitch, duv_w, duv_h);
    } else {
        surface_resize_bicubic_y_kernel<false><<<gy, block, 0, stream>>>(
            src.y, src.y_pitch, src.width, src.height,
            dst.y, dst.y_pitch, dst.width, dst.height);
        surface_resize_bicubic_uv_kernel<false><<<guv, block, 0, stream>>>(
            src.uv, src.uv_pitch, suv_w, suv_h,
            dst.uv, dst.uv_pitch, duv_w, duv_h);
    }
}

}  // namespace anires
