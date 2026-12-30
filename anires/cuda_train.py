"""ctypes wrapper for native SM86+ WMMA 3x3 C=32 and fused Block training kernels."""

import ctypes
from pathlib import Path

import torch
from torch.nn import functional as F

_LIB_PATH = Path(__file__).with_name("libanires_train.so")
_LEGACY_LIB_PATH = Path(__file__).with_name("libanimesr_train.so")
_LIB = None


def _load_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    lib_path = _LIB_PATH if _LIB_PATH.exists() else _LEGACY_LIB_PATH
    if not lib_path.exists() or not torch.cuda.is_available():
        return None
    major, _ = torch.cuda.get_device_capability()
    if major < 8:
        return None
    lib = ctypes.CDLL(str(lib_path))
    vp = ctypes.c_void_p
    ci = ctypes.c_int
    for sfx in ("bf16", "fp16"):
        getattr(lib, f"anires_conv3x3_c32_fwd_{sfx}").argtypes = [vp, vp, vp, vp, vp, ci, ci, ci, ci, vp]
        getattr(lib, f"anires_conv3x3_c32_fwd_{sfx}").restype = ci
        getattr(lib, f"anires_conv3x3_c32_dgrad_{sfx}").argtypes = [vp, vp, vp, vp, ci, ci, ci, vp]
        getattr(lib, f"anires_conv3x3_c32_dgrad_{sfx}").restype = ci
        getattr(lib, f"anires_conv3x3_c32_wgrad_{sfx}").argtypes = [vp, vp, vp, vp, vp, ci, ci, ci, vp]
        getattr(lib, f"anires_conv3x3_c32_wgrad_{sfx}").restype = ci
        getattr(lib, f"anires_block_end_fwd_{sfx}").argtypes = [
            vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, vp
        ]
        getattr(lib, f"anires_block_end_fwd_{sfx}").restype = ci
        getattr(lib, f"anires_gate_bwd_{sfx}").argtypes = [
            vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, vp
        ]
        getattr(lib, f"anires_gate_bwd_{sfx}").restype = ci
    _LIB = lib
    return lib


def is_available():
    return _load_lib() is not None


class _SM86Conv3x3C32(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, relu):
        lib = _load_lib()
        sfx = "bf16" if x.dtype == torch.bfloat16 else "fp16"
        x_cl = x.contiguous(memory_format=torch.channels_last)
        w_c = weight.to(dtype=x.dtype).contiguous()
        b_c = bias.to(dtype=x.dtype).contiguous() if bias is not None else None
        B, C, H, W = x_cl.shape
        out = torch.empty_like(x_cl, memory_format=torch.channels_last)
        rmask = torch.empty((B, H, W), device=x_cl.device, dtype=torch.int32) if relu else None
        stream = torch.cuda.current_stream(x_cl.device).cuda_stream
        err = getattr(lib, f"anires_conv3x3_c32_fwd_{sfx}")(
            x_cl.data_ptr(), w_c.data_ptr(),
            b_c.data_ptr() if b_c is not None else 0,
            out.data_ptr(), rmask.data_ptr() if relu else 0,
            B, H, W, 1 if relu else 0, stream,
        )
        if err != 0:
            raise RuntimeError(f"anires_conv3x3_c32_fwd_{sfx} failed: CUDA error {err}")

        ctx.sfx = sfx
        ctx.has_bias = bias is not None
        ctx.w_dtype = weight.dtype
        ctx.b_dtype = bias.dtype if bias is not None else None
        ctx.x_dtype = x.dtype
        ctx.relu = relu
        if relu:
            ctx.save_for_backward(x_cl, w_c, rmask)
        else:
            ctx.save_for_backward(x_cl, w_c)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        lib = _load_lib()
        sfx = ctx.sfx
        dy = grad_out.to(dtype=ctx.x_dtype).contiguous(memory_format=torch.channels_last)
        if ctx.relu:
            x_cl, w_c, rmask = ctx.saved_tensors
            mask_ptr = rmask.data_ptr()
        else:
            x_cl, w_c = ctx.saved_tensors
            mask_ptr = 0
        stream = torch.cuda.current_stream(dy.device).cuda_stream
        B, C, H, W = x_cl.shape
        dx = dW = db = None
        if ctx.needs_input_grad[0]:
            dx = torch.empty_like(x_cl, memory_format=torch.channels_last)
            err = getattr(lib, f"anires_conv3x3_c32_dgrad_{sfx}")(
                dy.data_ptr(), mask_ptr, w_c.data_ptr(), dx.data_ptr(), B, H, W, stream
            )
            if err != 0:
                raise RuntimeError(f"anires_conv3x3_c32_dgrad_{sfx} failed: CUDA error {err}")
        need_w = ctx.needs_input_grad[1]
        need_b = ctx.has_bias and ctx.needs_input_grad[2]
        if need_w or need_b:
            dw_fp32 = torch.empty((32, 32, 3, 3), device=x_cl.device, dtype=torch.float32)
            db_fp32 = torch.empty((32,), device=x_cl.device, dtype=torch.float32) if need_b else None
            err = getattr(lib, f"anires_conv3x3_c32_wgrad_{sfx}")(
                x_cl.data_ptr(), dy.data_ptr(), mask_ptr,
                dw_fp32.data_ptr(), db_fp32.data_ptr() if need_b else 0,
                B, H, W, stream,
            )
            if err != 0:
                raise RuntimeError(f"anires_conv3x3_c32_wgrad_{sfx} failed: CUDA error {err}")
            if need_w:
                dW = dw_fp32.to(ctx.w_dtype) if ctx.w_dtype != torch.float32 else dw_fp32
            if need_b:
                db = db_fp32.to(ctx.b_dtype) if ctx.b_dtype != torch.float32 else db_fp32
        return dx, dW, db, None


class _SM86BlockEndTanh(torch.autograd.Function):
    """Fused conv3x3(h2) + residual + 1x1 gate + 0.5*tanh + (x+r)*(1+p) forward & backward."""
    @staticmethod
    def forward(ctx, x, h2, w2, b2, wg, bg):
        lib = _load_lib()
        sfx = "bf16" if x.dtype == torch.bfloat16 else "fp16"
        x_cl = x.contiguous(memory_format=torch.channels_last)
        h_cl = h2.contiguous(memory_format=torch.channels_last)
        w2_c = w2.to(dtype=x.dtype).contiguous()
        b2_c = b2.to(dtype=x.dtype).contiguous()
        wg_c = wg.view(32, 32).to(dtype=x.dtype).contiguous()
        bg_c = bg.to(dtype=x.dtype).contiguous()
        B, C, H, W = x_cl.shape
        r_buf = torch.empty_like(x_cl, memory_format=torch.channels_last)
        p_buf = torch.empty_like(x_cl, memory_format=torch.channels_last)
        out = torch.empty_like(x_cl, memory_format=torch.channels_last)
        stream = torch.cuda.current_stream(x_cl.device).cuda_stream
        err = getattr(lib, f"anires_block_end_fwd_{sfx}")(
            x_cl.data_ptr(), h_cl.data_ptr(), w2_c.data_ptr(), b2_c.data_ptr(),
            wg_c.data_ptr(), bg_c.data_ptr(),
            r_buf.data_ptr(), p_buf.data_ptr(), out.data_ptr(),
            B, H, W, stream,
        )
        if err != 0:
            raise RuntimeError(f"anires_block_end_fwd_{sfx} failed: CUDA error {err}")
        ctx.sfx = sfx
        ctx.x_dtype = x.dtype
        ctx.w2_dtype = w2.dtype
        ctx.b2_dtype = b2.dtype
        ctx.wg_dtype = wg.dtype
        ctx.bg_dtype = bg.dtype
        ctx.wg_shape = wg.shape
        ctx.save_for_backward(x_cl, h_cl, r_buf, p_buf, w2_c, wg_c)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        lib = _load_lib()
        sfx = ctx.sfx
        x_cl, h_cl, r_buf, p_buf, w2_c, wg_c = ctx.saved_tensors
        dy = grad_out.to(dtype=ctx.x_dtype).contiguous(memory_format=torch.channels_last)
        B, C, H, W = x_cl.shape
        stream = torch.cuda.current_stream(dy.device).cuda_stream

        dx = torch.empty_like(x_cl, memory_format=torch.channels_last)
        dres = torch.empty_like(x_cl, memory_format=torch.channels_last)
        need_wg = ctx.needs_input_grad[4]
        need_bg = ctx.needs_input_grad[5]
        dwg_fp32 = torch.empty((32, 32), device=x_cl.device, dtype=torch.float32) if need_wg else None
        dbg_fp32 = torch.empty((32,), device=x_cl.device, dtype=torch.float32) if need_bg else None
        err = getattr(lib, f"anires_gate_bwd_{sfx}")(
            dy.data_ptr(), x_cl.data_ptr(), r_buf.data_ptr(), p_buf.data_ptr(), wg_c.data_ptr(),
            dx.data_ptr(), dres.data_ptr(),
            dwg_fp32.data_ptr() if need_wg else 0,
            dbg_fp32.data_ptr() if need_bg else 0,
            B, H, W, stream,
        )
        if err != 0:
            raise RuntimeError(f"anires_gate_bwd_{sfx} failed: CUDA error {err}")

        dh2 = dw2 = db2 = None
        if ctx.needs_input_grad[1]:
            dh2 = torch.empty_like(h_cl, memory_format=torch.channels_last)
            err = getattr(lib, f"anires_conv3x3_c32_dgrad_{sfx}")(
                dres.data_ptr(), 0, w2_c.data_ptr(), dh2.data_ptr(), B, H, W, stream
            )
            if err != 0:
                raise RuntimeError(f"anires_conv3x3_c32_dgrad_{sfx} failed: CUDA error {err}")
        need_w2 = ctx.needs_input_grad[2]
        need_b2 = ctx.needs_input_grad[3]
        if need_w2 or need_b2:
            dw2_fp32 = torch.empty((32, 32, 3, 3), device=x_cl.device, dtype=torch.float32)
            db2_fp32 = torch.empty((32,), device=x_cl.device, dtype=torch.float32) if need_b2 else None
            err = getattr(lib, f"anires_conv3x3_c32_wgrad_{sfx}")(
                h_cl.data_ptr(), dres.data_ptr(), 0,
                dw2_fp32.data_ptr(), db2_fp32.data_ptr() if need_b2 else 0,
                B, H, W, stream,
            )
            if err != 0:
                raise RuntimeError(f"anires_conv3x3_c32_wgrad_{sfx} failed: CUDA error {err}")
            if need_w2:
                dw2 = dw2_fp32.to(ctx.w2_dtype) if ctx.w2_dtype != torch.float32 else dw2_fp32
            if need_b2:
                db2 = db2_fp32.to(ctx.b2_dtype) if ctx.b2_dtype != torch.float32 else db2_fp32
        dwg = dwg_fp32.view(ctx.wg_shape).to(ctx.wg_dtype) if need_wg else None
        dbg = dbg_fp32.to(ctx.bg_dtype) if need_bg else None
        return dx, dh2, dw2, db2, dwg, dbg


def sm86_conv3x3_c32(x, weight, bias=None, relu=False):
    """Drop-in SM86 WMMA 3x3 C=32 conv (+ optional fused ReLU) for BF16/FP16 training."""
    if (
        x.is_cuda
        and x.shape[1] == 32
        and weight.shape == (32, 32, 3, 3)
        and (x.dtype in (torch.bfloat16, torch.float16) or torch.is_autocast_enabled())
        and is_available()
    ):
        if x.dtype not in (torch.bfloat16, torch.float16):
            x = x.to(dtype=torch.get_autocast_dtype("cuda"))
        return _SM86Conv3x3C32.apply(x, weight, bias, relu)
    out = F.conv2d(x, weight, bias, padding=1)
    return F.relu(out) if relu else out


def sm86_block_end_tanh(x, h2, w2, b2, wg, bg):
    """Drop-in fused Block tail (conv3x3 + residual + tanh gate) for C=32 BF16/FP16."""
    if (
        x.is_cuda
        and x.shape[1] == 32
        and w2.shape == (32, 32, 3, 3)
        and (x.dtype in (torch.bfloat16, torch.float16) or torch.is_autocast_enabled())
        and is_available()
    ):
        if x.dtype not in (torch.bfloat16, torch.float16):
            x = x.to(dtype=torch.get_autocast_dtype("cuda"))
        if h2.dtype != x.dtype:
            h2 = h2.to(dtype=x.dtype)
        return _SM86BlockEndTanh.apply(x, h2, w2, b2, wg, bg)
    r = F.conv2d(h2, w2, b2, padding=1)
    return (x + r) * (1 + 0.5 * F.conv2d(r, wg, bg).tanh())
