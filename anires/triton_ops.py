"""SM86-tuned Triton fused fidelity loss (single-pass forward + exact analytical grad)."""

import torch
import triton
import triton.language as tl


@triton.jit
def _sign(x):
    return tl.where(x > 0.0, 1.0, tl.where(x < 0.0, -1.0, 0.0))


@triton.jit
def _fidelity_loss_fwd_bwd_kernel(
    pred_ptr,
    target_ptr,
    grad_ptr,
    loss_ptr,
    B, C, H, W,
    ps_b, ps_c, ps_h, ps_w,
    ts_b, ts_c, ts_h, ts_w,
    gs_b, gs_c, gs_h, gs_w,
    inv_n, inv_ndx, inv_ndy,
    NEED_GRAD: tl.constexpr,
    BLOCK_W: tl.constexpr,  # number of 2x2 tiles along W (each tile covers 2 cols)
):
    # One program handles one (bc, h_pair, w_block) strip of 2 rows x (2*BLOCK_W) cols.
    pid_w = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_bc = tl.program_id(2)

    b = pid_bc // C
    c = pid_bc % C
    y0 = pid_h * 2
    y1 = y0 + 1

    tw = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    x0 = tw * 2
    x1 = x0 + 1
    m = x1 < W  # H and W are guaranteed even

    p_base = pred_ptr + b * ps_b + c * ps_c
    t_base = target_ptr + b * ts_b + c * ts_c

    # Load 2x2 center tile (in registers).
    p00 = tl.load(p_base + y0 * ps_h + x0 * ps_w, mask=m, other=0.0).to(tl.float32)
    p01 = tl.load(p_base + y0 * ps_h + x1 * ps_w, mask=m, other=0.0).to(tl.float32)
    p10 = tl.load(p_base + y1 * ps_h + x0 * ps_w, mask=m, other=0.0).to(tl.float32)
    p11 = tl.load(p_base + y1 * ps_h + x1 * ps_w, mask=m, other=0.0).to(tl.float32)

    t00 = tl.load(t_base + y0 * ts_h + x0 * ts_w, mask=m, other=0.0).to(tl.float32)
    t01 = tl.load(t_base + y0 * ts_h + x1 * ts_w, mask=m, other=0.0).to(tl.float32)
    t10 = tl.load(t_base + y1 * ts_h + x0 * ts_w, mask=m, other=0.0).to(tl.float32)
    t11 = tl.load(t_base + y1 * ts_h + x1 * ts_w, mask=m, other=0.0).to(tl.float32)

    e00 = p00 - t00
    e01 = p01 - t01
    e10 = p10 - t10
    e11 = p11 - t11

    # 1. Charbonnier pixel term
    r00 = tl.sqrt(e00 * e00 + 1e-6)
    r01 = tl.sqrt(e01 * e01 + 1e-6)
    r10 = tl.sqrt(e10 * e10 + 1e-6)
    r11 = tl.sqrt(e11 * e11 + 1e-6)
    pix_sum = tl.sum(tl.where(m, r00 + r01 + r10 + r11, 0.0), axis=0)

    # 2. 2x2 high-frequency L1 term
    avg = 0.25 * (e00 + e01 + e10 + e11)
    d00 = e00 - avg
    d01 = e01 - avg
    d10 = e10 - avg
    d11 = e11 - avg
    freq_sum = tl.sum(tl.where(m, tl.abs(d00) + tl.abs(d01) + tl.abs(d10) + tl.abs(d11), 0.0), axis=0)

    # 3. Load 1-px halo needed for horizontal (left/right) and vertical (up/down) diffs
    has_left = m & (x0 > 0)
    has_right = m & (x1 + 1 < W)
    has_up = m & (y0 > 0)
    has_down = m & (y1 + 1 < H)

    e0_l = tl.load(p_base + y0 * ps_h + (x0 - 1) * ps_w, mask=has_left, other=0.0).to(tl.float32) - \
           tl.load(t_base + y0 * ts_h + (x0 - 1) * ts_w, mask=has_left, other=0.0).to(tl.float32)
    e1_l = tl.load(p_base + y1 * ps_h + (x0 - 1) * ps_w, mask=has_left, other=0.0).to(tl.float32) - \
           tl.load(t_base + y1 * ts_h + (x0 - 1) * ts_w, mask=has_left, other=0.0).to(tl.float32)
    t0_l = tl.load(t_base + y0 * ts_h + (x0 - 1) * ts_w, mask=has_left, other=0.0).to(tl.float32)
    t1_l = tl.load(t_base + y1 * ts_h + (x0 - 1) * ts_w, mask=has_left, other=0.0).to(tl.float32)

    e0_r = tl.load(p_base + y0 * ps_h + (x1 + 1) * ps_w, mask=has_right, other=0.0).to(tl.float32) - \
           tl.load(t_base + y0 * ts_h + (x1 + 1) * ts_w, mask=has_right, other=0.0).to(tl.float32)
    e1_r = tl.load(p_base + y1 * ps_h + (x1 + 1) * ps_w, mask=has_right, other=0.0).to(tl.float32) - \
           tl.load(t_base + y1 * ts_h + (x1 + 1) * ts_w, mask=has_right, other=0.0).to(tl.float32)
    t0_r = tl.load(t_base + y0 * ts_h + (x1 + 1) * ts_w, mask=has_right, other=0.0).to(tl.float32)
    t1_r = tl.load(t_base + y1 * ts_h + (x1 + 1) * ts_w, mask=has_right, other=0.0).to(tl.float32)

    e_u0 = tl.load(p_base + (y0 - 1) * ps_h + x0 * ps_w, mask=has_up, other=0.0).to(tl.float32) - \
           tl.load(t_base + (y0 - 1) * ts_h + x0 * ts_w, mask=has_up, other=0.0).to(tl.float32)
    e_u1 = tl.load(p_base + (y0 - 1) * ps_h + x1 * ps_w, mask=has_up, other=0.0).to(tl.float32) - \
           tl.load(t_base + (y0 - 1) * ts_h + x1 * ts_w, mask=has_up, other=0.0).to(tl.float32)
    t_u0 = tl.load(t_base + (y0 - 1) * ts_h + x0 * ts_w, mask=has_up, other=0.0).to(tl.float32)
    t_u1 = tl.load(t_base + (y0 - 1) * ts_h + x1 * ts_w, mask=has_up, other=0.0).to(tl.float32)

    e_d0 = tl.load(p_base + (y1 + 1) * ps_h + x0 * ps_w, mask=has_down, other=0.0).to(tl.float32) - \
           tl.load(t_base + (y1 + 1) * ts_h + x0 * ts_w, mask=has_down, other=0.0).to(tl.float32)
    e_d1 = tl.load(p_base + (y1 + 1) * ps_h + x1 * ps_w, mask=has_down, other=0.0).to(tl.float32) - \
           tl.load(t_base + (y1 + 1) * ts_h + x1 * ts_w, mask=has_down, other=0.0).to(tl.float32)
    t_d0 = tl.load(t_base + (y1 + 1) * ts_h + x0 * ts_w, mask=has_down, other=0.0).to(tl.float32)
    t_d1 = tl.load(t_base + (y1 + 1) * ts_h + x1 * ts_w, mask=has_down, other=0.0).to(tl.float32)

    # Own horizontal diffs (originating at x0 -> x1, and x1 -> x1+1)
    dx0_in = e01 - e00
    dx1_in = e11 - e10
    fx0_in = tl.where(tl.abs(t01 - t00) < 0.02, 1.0, 0.0)
    fx1_in = tl.where(tl.abs(t11 - t10) < 0.02, 1.0, 0.0)

    dx0_r = e0_r - e01
    dx1_r = e1_r - e11
    fx0_r = tl.where(tl.abs(t0_r - t01) < 0.02, 1.0, 0.0)
    fx1_r = tl.where(tl.abs(t1_r - t11) < 0.02, 1.0, 0.0)

    # Own vertical diffs (originating at y0 -> y1, and y1 -> y1+1)
    dy_in0 = e10 - e00
    dy_in1 = e11 - e01
    fy_in0 = tl.where(tl.abs(t10 - t00) < 0.02, 1.0, 0.0)
    fy_in1 = tl.where(tl.abs(t11 - t01) < 0.02, 1.0, 0.0)

    dy_d0 = e_d0 - e10
    dy_d1 = e_d1 - e11
    fy_d0 = tl.where(tl.abs(t_d0 - t10) < 0.02, 1.0, 0.0)
    fy_d1 = tl.where(tl.abs(t_d1 - t11) < 0.02, 1.0, 0.0)

    # Accumulate scalar loss (each diff pair counted once by its left/top pixel).
    ex_sum = tl.sum(
        tl.where(m, tl.abs(dx0_in) + tl.abs(dx1_in), 0.0) +
        tl.where(has_right, tl.abs(dx0_r) + tl.abs(dx1_r), 0.0),
        axis=0,
    )
    fx_sum = tl.sum(
        tl.where(m, tl.abs(dx0_in) * fx0_in + tl.abs(dx1_in) * fx1_in, 0.0) +
        tl.where(has_right, tl.abs(dx0_r) * fx0_r + tl.abs(dx1_r) * fx1_r, 0.0),
        axis=0,
    )
    ey_sum = tl.sum(
        tl.where(m, tl.abs(dy_in0) + tl.abs(dy_in1), 0.0) +
        tl.where(has_down, tl.abs(dy_d0) + tl.abs(dy_d1), 0.0),
        axis=0,
    )
    fy_sum = tl.sum(
        tl.where(m, tl.abs(dy_in0) * fy_in0 + tl.abs(dy_in1) * fy_in1, 0.0) +
        tl.where(has_down, tl.abs(dy_d0) * fy_d0 + tl.abs(dy_d1) * fy_d1, 0.0),
        axis=0,
    )

    tile_loss = (
        (pix_sum + 0.05 * freq_sum) * inv_n
        + (0.05 * ex_sum + 0.025 * fx_sum) * inv_ndx
        + (0.05 * ey_sum + 0.025 * fy_sum) * inv_ndy
    )
    tl.atomic_add(loss_ptr, tile_loss)

    if NEED_GRAD:
        # Incoming diffs from left/top neighbors for exact gradient
        dx0_l = e00 - e0_l
        dx1_l = e10 - e1_l
        fx0_l = tl.where(tl.abs(t00 - t0_l) < 0.02, 1.0, 0.0)
        fx1_l = tl.where(tl.abs(t10 - t1_l) < 0.02, 1.0, 0.0)

        dy_u0 = e00 - e_u0
        dy_u1 = e01 - e_u1
        fy_u0 = tl.where(tl.abs(t00 - t_u0) < 0.02, 1.0, 0.0)
        fy_u1 = tl.where(tl.abs(t01 - t_u1) < 0.02, 1.0, 0.0)

        # Frequency gradient
        s00 = _sign(d00)
        s01 = _sign(d01)
        s10 = _sign(d10)
        s11 = _sign(d11)
        s_avg = 0.25 * (s00 + s01 + s10 + s11)

        g00 = (e00 / r00 + 0.05 * (s00 - s_avg)) * inv_n
        g01 = (e01 / r01 + 0.05 * (s01 - s_avg)) * inv_n
        g10 = (e10 / r10 + 0.05 * (s10 - s_avg)) * inv_n
        g11 = (e11 / r11 + 0.05 * (s11 - s_avg)) * inv_n

        # Horizontal edge + flat grads
        wx0_in = (0.05 + 0.025 * fx0_in) * inv_ndx * _sign(dx0_in)
        wx1_in = (0.05 + 0.025 * fx1_in) * inv_ndx * _sign(dx1_in)
        wx0_l = tl.where(has_left, (0.05 + 0.025 * fx0_l) * inv_ndx * _sign(dx0_l), 0.0)
        wx1_l = tl.where(has_left, (0.05 + 0.025 * fx1_l) * inv_ndx * _sign(dx1_l), 0.0)
        wx0_r = tl.where(has_right, (0.05 + 0.025 * fx0_r) * inv_ndx * _sign(dx0_r), 0.0)
        wx1_r = tl.where(has_right, (0.05 + 0.025 * fx1_r) * inv_ndx * _sign(dx1_r), 0.0)

        g00 = g00 - wx0_in + wx0_l
        g01 = g01 + wx0_in - wx0_r
        g10 = g10 - wx1_in + wx1_l
        g11 = g11 + wx1_in - wx1_r

        # Vertical edge + flat grads
        wy_in0 = (0.05 + 0.025 * fy_in0) * inv_ndy * _sign(dy_in0)
        wy_in1 = (0.05 + 0.025 * fy_in1) * inv_ndy * _sign(dy_in1)
        wy_u0 = tl.where(has_up, (0.05 + 0.025 * fy_u0) * inv_ndy * _sign(dy_u0), 0.0)
        wy_u1 = tl.where(has_up, (0.05 + 0.025 * fy_u1) * inv_ndy * _sign(dy_u1), 0.0)
        wy_d0 = tl.where(has_down, (0.05 + 0.025 * fy_d0) * inv_ndy * _sign(dy_d0), 0.0)
        wy_d1 = tl.where(has_down, (0.05 + 0.025 * fy_d1) * inv_ndy * _sign(dy_d1), 0.0)

        g00 = g00 - wy_in0 + wy_u0
        g01 = g01 - wy_in1 + wy_u1
        g10 = g10 + wy_in0 - wy_d0
        g11 = g11 + wy_in1 - wy_d1

        g_base = grad_ptr + b * gs_b + c * gs_c
        tl.store(g_base + y0 * gs_h + x0 * gs_w, g00, mask=m)
        tl.store(g_base + y0 * gs_h + x1 * gs_w, g01, mask=m)
        tl.store(g_base + y1 * gs_h + x0 * gs_w, g10, mask=m)
        tl.store(g_base + y1 * gs_h + x1 * gs_w, g11, mask=m)


class _FusedFidelityLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pred, target):
        B, C, H, W = pred.shape
        if H % 2 != 0 or W % 2 != 0:
            raise ValueError("fused_fidelity_loss requires even H and W")
        need_grad = pred.requires_grad
        loss = torch.zeros((), device=pred.device, dtype=torch.float32)
        if need_grad:
            grad = torch.empty_like(pred, dtype=torch.float32)
        else:
            grad = pred  # unused when NEED_GRAD=False
        BLOCK_W = 32 if (W // 2) <= 64 else 64
        grid = (triton.cdiv(W // 2, BLOCK_W), H // 2, B * C)
        _fidelity_loss_fwd_bwd_kernel[grid](
            pred, target, grad, loss,
            B, C, H, W,
            *pred.stride(),
            *target.stride(),
            *grad.stride(),
            1.0 / (B * C * H * W),
            1.0 / (B * C * H * (W - 1)),
            1.0 / (B * C * (H - 1) * W),
            NEED_GRAD=need_grad,
            BLOCK_W=BLOCK_W,
            num_warps=4,
        )
        if need_grad:
            ctx.save_for_backward(grad)
        return loss

    @staticmethod
    def backward(ctx, grad_output):
        (grad,) = ctx.saved_tensors
        return grad * grad_output, None


def fused_fidelity_loss(pred, target):
    """Drop-in SM86 Triton replacement for animesr.train.fidelity_loss."""
    if not pred.is_cuda:
        from .train import fidelity_loss
        return fidelity_loss(pred, target)
    return _FusedFidelityLoss.apply(pred, target)
