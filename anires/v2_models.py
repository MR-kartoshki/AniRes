"""AniRes v2 candidate architecture family, foldable edge branches, and cost model."""

from __future__ import annotations

import copy
from typing import Iterable

import torch
from torch import nn
from torch.nn import functional as F

from .model import AniRes as V1AniRes


def _make_edge_basis(channels: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Fixed 3x3 Sobel-x, Sobel-y, and Laplacian basis packed as [3*C, 1, 3, 3]."""
    sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=dtype)
    sobel_y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=dtype)
    lap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=dtype)
    stack = torch.stack([sobel_x, sobel_y, lap], dim=0)  # [3, 3, 3]
    # Group ordering: for each channel c, filters (sx, sy, lap) at indices 3c..3c+2
    return stack.unsqueeze(1).repeat(channels, 1, 1, 1)  # [3*C, 1, 3, 3]


def _fold_edge_branch(proj_weight: torch.Tensor, edge_scale: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """Algebraically compose bias-free 1x1 proj [3*O, I, 1, 1] -> depthwise 3x3 basis [3*O, 1, 3, 3].

    For each output channel o and basis filter b in {0,1,2}:
        W_edge[o, i, ky, kx] = sum_b (edge_scale[o, b] * proj[3o+b, i] * basis[b, ky, kx])
    """
    out_ch, in_ch = proj_weight.shape[0] // 3, proj_weight.shape[1]
    proj = proj_weight.view(out_ch, 3, in_ch)  # [O, 3, I]
    b_filt = basis.view(out_ch, 3, 9)  # [O, 3, 9]
    scaled = proj * edge_scale.unsqueeze(-1)  # [O, 3, I]
    # [O, I, 9] -> [O, I, 3, 3]
    return torch.einsum("obi,obk->oik", scaled, b_filt).reshape(out_ch, in_ch, 3, 3)


class RepConvV2(nn.Module):
    """Foldable 3x3 conv supporting unequal widths and optional ECBSR-style edge branch."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        *,
        edge_rep: bool = False,
        diff_rep: bool = True,
        zero_init: bool = False,
    ) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.has_identity = in_ch == out_ch
        self.edge_rep = edge_rep
        self.diff_rep = diff_rep

        self.dense = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.point = nn.Conv2d(in_ch, out_ch, 1)
        if self.has_identity:
            self.register_buffer("identity", torch.eye(out_ch)[:, :, None, None], persistent=False)
        else:
            self.identity = None

        if edge_rep:
            # Bias-free 1x1 projection keeps exact zero-padding equivalence with a single 3x3 conv.
            self.edge_proj = nn.Conv2d(in_ch, 3 * out_ch, 1, bias=False)
            self.edge_scale = nn.Parameter(torch.zeros(out_ch, 3))
            self.register_buffer("edge_basis", _make_edge_basis(out_ch), persistent=False)
            nn.init.kaiming_normal_(self.edge_proj.weight, nonlinearity="linear")
        else:
            self.edge_proj = None
            self.edge_scale = None
            self.edge_basis = None

        if zero_init:
            with torch.no_grad():
                if self.has_identity and self.identity is not None:
                    self.dense.weight.copy_(-F.pad(self.identity, (1,) * 4))
                else:
                    self.dense.weight.zero_()
                self.dense.bias.zero_()
                self.point.weight.zero_()
                self.point.bias.zero_()
                if self.edge_scale is not None:
                    self.edge_scale.zero_()

    def _effective_params(self) -> tuple[torch.Tensor, torch.Tensor]:
        weight = self.dense.weight + F.pad(self.point.weight, (1,) * 4)
        if self.has_identity and self.identity is not None:
            weight = weight + F.pad(self.identity.to(weight.dtype), (1,) * 4)
        if self.edge_rep and self.edge_proj is not None and self.edge_scale is not None and self.edge_basis is not None:
            w_edge = _fold_edge_branch(
                self.edge_proj.weight,
                self.edge_scale,
                self.edge_basis.to(weight.dtype),
            )
            weight = weight + w_edge
        bias = self.dense.bias + self.point.bias
        return weight, bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.diff_rep:
            weight, bias = self._effective_params()
            return F.conv2d(x, weight, bias, padding=1)
        out = self.dense(x) + self.point(x)
        if self.has_identity:
            out = out + x
        if self.edge_rep and self.edge_proj is not None and self.edge_scale is not None and self.edge_basis is not None:
            h = self.edge_proj(x)
            e = F.conv2d(h, self.edge_basis.to(h.dtype), padding=1, groups=self.out_ch * 3)
            e = (e.view(x.shape[0], self.out_ch, 3, x.shape[2], x.shape[3]) * self.edge_scale.view(1, self.out_ch, 3, 1, 1)).sum(dim=2)
            out = out + e
        return out

    @torch.no_grad()
    def fold(self) -> nn.Conv2d:
        weight, bias = self._effective_params()
        conv = nn.Conv2d(self.in_ch, self.out_ch, 3, padding=1, device=weight.device, dtype=weight.dtype)
        conv.weight.copy_(weight)
        conv.bias.copy_(bias)
        return conv


def _fold_module_tree(module: nn.Module) -> None:
    for name, child in list(module.named_children()):
        if isinstance(child, RepConvV2):
            setattr(module, name, child.fold())
        elif hasattr(child, "fold") and callable(child.fold) and not isinstance(child, AniResV2):
            setattr(module, name, child.fold())
        else:
            _fold_module_tree(child)


def _apply_gate(x: torch.Tensor, residual: torch.Tensor, gate: nn.Module | None, gate_kind: str) -> torch.Tensor:
    output = x + residual
    if gate is None:
        return output
    projection = gate(residual)
    if gate_kind == "tanh":
        projection = 0.5 * projection.tanh()
    return output * (1.0 + projection)


class ConvBlock(nn.Module):
    """3-conv residual block supporting dense C->C->C->C and bottleneck C->K->K->C."""

    def __init__(
        self,
        width: int,
        inner: int,
        gate: str = "tanh",
        *,
        edge_rep: bool = False,
        diff_rep: bool = True,
    ) -> None:
        super().__init__()
        self.width = width
        self.inner = inner
        self.gate_kind = gate
        self.body = nn.Sequential(
            RepConvV2(width, inner, edge_rep=edge_rep, diff_rep=diff_rep),
            nn.ReLU(),
            RepConvV2(inner, inner, edge_rep=edge_rep, diff_rep=diff_rep),
            nn.ReLU(),
            RepConvV2(inner, width, edge_rep=edge_rep, diff_rep=diff_rep, zero_init=True),
        )
        self.gate = nn.Conv2d(width, width, 1) if gate != "none" else None
        if self.gate is not None:
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _apply_gate(x, self.body(x), self.gate, self.gate_kind)


class ExpandBlock(nn.Module):
    """WSR-inspired 2-conv wide nonlinear expansion block C->E->C (E > C)."""

    def __init__(
        self,
        width: int,
        expand: int,
        gate: str = "tanh",
        *,
        edge_rep: bool = False,
        diff_rep: bool = True,
    ) -> None:
        super().__init__()
        self.width = width
        self.expand = expand
        self.gate_kind = gate
        self.body = nn.Sequential(
            RepConvV2(width, expand, edge_rep=edge_rep, diff_rep=diff_rep),
            nn.ReLU(),
            RepConvV2(expand, width, edge_rep=edge_rep, diff_rep=diff_rep, zero_init=True),
        )
        self.gate = nn.Conv2d(width, width, 1) if gate != "none" else None
        if self.gate is not None:
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _apply_gate(x, self.body(x), self.gate, self.gate_kind)


class PartialBlock(nn.Module):
    """FasterNet-inspired partial-spatial block: 2x 3x3 on active_ch, bypass rest, 1x1 mix."""

    def __init__(
        self,
        width: int,
        active: int,
        gate: str = "tanh",
        *,
        edge_rep: bool = False,
        diff_rep: bool = True,
    ) -> None:
        super().__init__()
        self.width = width
        self.active = active
        self.gate_kind = gate
        self.spatial = nn.Sequential(
            RepConvV2(active, active, edge_rep=edge_rep, diff_rep=diff_rep),
            nn.ReLU(),
            RepConvV2(active, active, edge_rep=edge_rep, diff_rep=diff_rep),
            nn.ReLU(),
        )
        self.mix = nn.Conv2d(width, width, 1)
        nn.init.zeros_(self.mix.weight)
        nn.init.zeros_(self.mix.bias)
        self.gate = nn.Conv2d(width, width, 1) if gate != "none" else None
        if self.gate is not None:
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.spatial(x[:, : self.active])
        b = x[:, self.active :]
        r = self.mix(torch.cat([a, b], dim=1))
        return _apply_gate(x, r, self.gate, self.gate_kind)


class PhaseHead(nn.Module):
    """Direct phase head mapping coarse features [B, C, H/p, W/p] -> RGB [B, 3, H*s, W*s]."""

    def __init__(self, width: int, scale: int, p: int, kernel: int = 3, in_nc: int = 3) -> None:
        super().__init__()
        self.scale = scale
        self.p = p
        self.kernel = kernel
        out_ch = in_nc * (p * scale) ** 2
        pad = kernel // 2
        self.proj = nn.Conv2d(width, out_ch, kernel, padding=pad)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.shuffle = nn.PixelShuffle(p * scale)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.shuffle(self.proj(features))


class YUVPhaseHead(nn.Module):
    """Native YUV420 phase head predicting Y at H*s x W*s and UV at (H*s/2) x (W*s/2)."""

    def __init__(self, width: int, scale: int, p: int, kernel: int = 3) -> None:
        super().__init__()
        assert p % 2 == 0, "Native YUV420 head requires even contraction p"
        self.scale = scale
        self.p = p
        self.kernel = kernel
        pad = kernel // 2
        y_ch = (p * scale) ** 2
        uv_ch = 2 * ((p // 2) * scale) ** 2
        self.y_proj = nn.Conv2d(width, y_ch, kernel, padding=pad)
        self.uv_proj = nn.Conv2d(width, uv_ch, kernel, padding=pad)
        nn.init.zeros_(self.y_proj.weight)
        nn.init.zeros_(self.y_proj.bias)
        nn.init.zeros_(self.uv_proj.weight)
        nn.init.zeros_(self.uv_proj.bias)
        self.y_shuffle = nn.PixelShuffle(p * scale)
        self.uv_shuffle = nn.PixelShuffle((p // 2) * scale)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.y_shuffle(self.y_proj(features)), self.uv_shuffle(self.uv_proj(features))


class DetailStream(nn.Module):
    """Narrow WSR-inspired full-resolution detail stream modulated by coarse context gate."""

    def __init__(
        self,
        detail_ch: int,
        context_ch: int,
        scales: Iterable[int],
        *,
        in_nc: int = 3,
        edge_rep: bool = False,
        diff_rep: bool = True,
    ) -> None:
        super().__init__()
        self.detail_ch = detail_ch
        self.conv1 = RepConvV2(in_nc, detail_ch, edge_rep=edge_rep, diff_rep=diff_rep)
        self.conv2 = RepConvV2(detail_ch, detail_ch, edge_rep=edge_rep, diff_rep=diff_rep)
        self.ctx_gate = nn.Conv2d(context_ch, detail_ch, 1)
        nn.init.zeros_(self.ctx_gate.weight)
        nn.init.zeros_(self.ctx_gate.bias)
        self.heads = nn.ModuleDict()
        for s in scales:
            head = nn.Conv2d(detail_ch, in_nc * s * s, 1)
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
            self.heads[str(s)] = head

    def forward(self, rgb: torch.Tensor, ctx: torch.Tensor, scale: int) -> torch.Tensor:
        d = F.relu(self.conv1(rgb))
        d = F.relu(self.conv2(d))
        g = F.interpolate(0.5 * self.ctx_gate(ctx).tanh(), size=rgb.shape[-2:], mode="bilinear", align_corners=False)
        d = d * (1.0 + g)
        return F.pixel_shuffle(self.heads[str(scale)](d), scale)


def _aligned_bicubic(x: torch.Tensor, scale: int) -> torch.Tensor:
    return F.interpolate(x, scale_factor=scale, mode="bicubic", align_corners=False)


class AniResV2(nn.Module):
    """Unified AniRes v2 candidate container supporting polyphase RGB/YUV, dual-rate, and multi-scale."""

    def __init__(
        self,
        *,
        name: str,
        p: int = 2,
        width: int = 48,
        inner: int = 32,
        blocks: int = 5,
        block_kind: str = "conv",
        gate: str = "tanh",
        scales: tuple[int, ...] = (2,),
        head_kernel: int = 3,
        pre_stem_ch: int = 0,
        detail_ch: int = 0,
        native_yuv: bool = False,
        learned_skip: bool = False,
        edge_rep: bool = False,
        diff_rep: bool = True,
        in_nc: int = 3,
    ) -> None:
        super().__init__()
        self.arch_name = name
        self.p = p
        self.width = width
        self.inner = inner
        self.num_blocks = blocks
        self.block_kind = block_kind
        self.gate_kind = gate
        self.scales = scales
        self.head_kernel = head_kernel
        self.pre_stem_ch = pre_stem_ch
        self.detail_ch = detail_ch
        self.native_yuv = native_yuv
        self.learned_skip = learned_skip
        self.in_nc = in_nc

        if native_yuv:
            assert p % 2 == 0, "native_yuv requires even p"
            stem_in = p * p + 2 * (p // 2) * (p // 2)
            self.pre_stem = None
            self.stem = nn.Sequential(nn.Conv2d(stem_in, width, 3, padding=1), nn.ReLU())
        elif pre_stem_ch > 0:
            self.pre_stem = nn.Sequential(nn.Conv2d(in_nc, pre_stem_ch, 3, padding=1), nn.ReLU())
            self.stem = nn.Sequential(nn.Conv2d(pre_stem_ch * p * p, width, 1), nn.ReLU())
        else:
            self.pre_stem = None
            self.stem = nn.Sequential(nn.Conv2d(in_nc * p * p, width, 3, padding=1), nn.ReLU())

        body_layers = []
        for _ in range(blocks):
            if block_kind == "conv":
                body_layers.append(ConvBlock(width, inner, gate=gate, edge_rep=edge_rep, diff_rep=diff_rep))
            elif block_kind == "expand":
                body_layers.append(ExpandBlock(width, inner, gate=gate, edge_rep=edge_rep, diff_rep=diff_rep))
            elif block_kind == "partial":
                body_layers.append(PartialBlock(width, inner, gate=gate, edge_rep=edge_rep, diff_rep=diff_rep))
            else:
                raise ValueError(f"Unknown block_kind: {block_kind}")
        self.body = nn.Sequential(*body_layers)

        if native_yuv:
            self.heads = nn.ModuleDict({str(s): YUVPhaseHead(width, s, p, kernel=head_kernel) for s in scales})
        else:
            self.heads = nn.ModuleDict({str(s): PhaseHead(width, s, p, kernel=head_kernel, in_nc=in_nc) for s in scales})

        if detail_ch > 0 and not native_yuv:
            self.detail = DetailStream(detail_ch, width, scales, in_nc=in_nc, edge_rep=edge_rep, diff_rep=diff_rep)
        else:
            self.detail = None

        if learned_skip and not native_yuv:
            self.skips = nn.ModuleDict()
            for s in scales:
                skip_conv = nn.Conv2d(in_nc, in_nc * s * s, 3, padding=1, groups=in_nc)
                nn.init.zeros_(skip_conv.bias)
                with torch.no_grad():
                    skip_conv.weight.zero_()
                    skip_conv.weight[:, 0, 1, 1] = 1.0
                self.skips[str(s)] = skip_conv
        else:
            self.skips = None

    def _pad_to_p(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        _, _, h, w = x.shape
        pad_h = (self.p - (h % self.p)) % self.p
        pad_w = (self.p - (w % self.p)) % self.p
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
        return x, h, w

    def forward(self, x, scale: int = 2):
        if self.native_yuv:
            y_in, uv_in = x
            _, _, h, w = y_in.shape
            pad_h = (self.p - (h % self.p)) % self.p
            pad_w = (self.p - (w % self.p)) % self.p
            if pad_h or pad_w:
                y_in = F.pad(y_in, (0, pad_w, 0, pad_h), mode="replicate")
                uv_in = F.pad(uv_in, (0, pad_w // 2, 0, pad_h // 2), mode="replicate")
            yf = F.pixel_unshuffle(y_in, self.p)
            uvf = F.pixel_unshuffle(uv_in, self.p // 2)
            feat = self.body(self.stem(torch.cat([yf, uvf], dim=1)))
            dy, duv = self.heads[str(scale)](feat)
            y_out = _aligned_bicubic(y_in, scale) + dy
            uv_out = _aligned_bicubic(uv_in, scale) + duv
            if pad_h or pad_w:
                y_out = y_out[:, :, : h * scale, : w * scale]
                uv_out = uv_out[:, :, : (h * scale) // 2, : (w * scale) // 2]
            return y_out, uv_out

        xp, h, w = self._pad_to_p(x)
        if self.pre_stem is not None:
            ps = self.pre_stem(xp)
            feat = self.stem(F.pixel_unshuffle(ps, self.p))
        else:
            feat = self.stem(F.pixel_unshuffle(xp, self.p))
        feat = self.body(feat)
        if self.skips is not None:
            base = F.pixel_shuffle(self.skips[str(scale)](xp), scale)
        else:
            base = _aligned_bicubic(xp, scale)
        out = base + self.heads[str(scale)](feat)
        if self.detail is not None:
            out = out + self.detail(xp, feat, scale)
        if out.shape[-2] != h * scale or out.shape[-1] != w * scale:
            out = out[:, :, : h * scale, : w * scale]
        return out

    def folded(self) -> "AniResV2":
        model = copy.deepcopy(self).eval()
        _fold_module_tree(model)
        return model


class V1Wrapper(nn.Module):
    """Thin wrapper matching AniResV2 metadata/API for exact V1-R baseline."""

    def __init__(self, scales: tuple[int, ...] = (2,), diff_rep: bool = True) -> None:
        super().__init__()
        self.arch_name = "V1-R"
        self.p = 1
        self.width = 32
        self.inner = 32
        self.num_blocks = 5
        self.scales = scales
        self.native_yuv = False
        self.detail = None
        self.net = V1AniRes(width=32, blocks=5, gate="tanh", scales=scales, diff_rep=diff_rep)

    def forward(self, x: torch.Tensor, scale: int = 2) -> torch.Tensor:
        return self.net(x, scale=scale)

    def folded(self) -> "V1Wrapper":
        clone = copy.deepcopy(self).eval()
        clone.net = clone.net.folded()
        return clone


CANDIDATE_SPECS: dict[str, dict] = {
    "V1-R": dict(kind="v1"),
    "PU32-5": dict(p=2, width=32, inner=32, blocks=5, block_kind="conv"),
    "PU48-5": dict(p=2, width=48, inner=48, blocks=5, block_kind="conv"),
    "PU64-4": dict(p=2, width=64, inner=64, blocks=4, block_kind="conv"),
    "B48/32-5": dict(p=2, width=48, inner=32, blocks=5, block_kind="conv"),
    "B64/32-5": dict(p=2, width=64, inner=32, blocks=5, block_kind="conv"),
    "H16/48-5": dict(p=2, width=48, inner=48, blocks=5, block_kind="conv", pre_stem_ch=16),
    "P48/32-5": dict(p=2, width=48, inner=32, blocks=5, block_kind="partial"),
    "PU4-64": dict(p=4, width=64, inner=64, blocks=5, block_kind="conv"),
    "PU4-96": dict(p=4, width=96, inner=96, blocks=5, block_kind="conv"),
    "DR-PU4-64/16": dict(p=4, width=64, inner=64, blocks=5, block_kind="conv", detail_ch=16),
    "DR-PU2-48/16": dict(p=2, width=48, inner=48, blocks=5, block_kind="conv", detail_ch=16),
    "WSR-Exp48/64": dict(p=2, width=48, inner=64, blocks=5, block_kind="expand"),
    "WSR-Exp64/96": dict(p=2, width=64, inner=96, blocks=5, block_kind="expand"),
    "WSR-Exp64/128": dict(p=2, width=64, inner=128, blocks=5, block_kind="expand"),
    "WSR-Exp64/96-Near": dict(p=2, width=64, inner=96, blocks=5, block_kind="expand", learned_skip=True),
    "WSR-Exp64/96-B6": dict(p=2, width=64, inner=96, blocks=6, block_kind="expand", learned_skip=True),
    "PU64-6": dict(p=2, width=64, inner=64, blocks=6, block_kind="conv", learned_skip=True),
    "DR-Exp64/96-16": dict(p=2, width=64, inner=96, blocks=5, block_kind="expand", detail_ch=16, learned_skip=True),
    "WSR-Exp96/128": dict(p=2, width=96, inner=128, blocks=5, block_kind="expand", learned_skip=True),
    # Large scale-specific WSR-Exp ceiling presets (fixed bicubic skip)
    "WSR-Exp64/128-B6": dict(p=2, width=64, inner=128, blocks=6, block_kind="expand"),
    "WSR-Exp64/160": dict(p=2, width=64, inner=160, blocks=5, block_kind="expand"),
    "WSR-Exp80/160": dict(p=2, width=80, inner=160, blocks=5, block_kind="expand"),
    "WSR-Exp96/128-Bic": dict(p=2, width=96, inner=128, blocks=5, block_kind="expand"),
    "WSR-Exp96/160": dict(p=2, width=96, inner=160, blocks=5, block_kind="expand"),
    "WSR-Exp96/192": dict(p=2, width=96, inner=192, blocks=5, block_kind="expand"),
    "WSR-Exp96/160-B6": dict(p=2, width=96, inner=160, blocks=6, block_kind="expand"),
    "WSR-Exp96/192-B6": dict(p=2, width=96, inner=192, blocks=6, block_kind="expand"),
    "WSR-Exp128/192-B6": dict(p=2, width=128, inner=192, blocks=6, block_kind="expand"),
    "WSR-Exp128/256-B6": dict(p=2, width=128, inner=256, blocks=6, block_kind="expand"),
    "WSR-Exp128/256-B8": dict(p=2, width=128, inner=256, blocks=8, block_kind="expand"),
    "WSR-Exp128/256-B10": dict(p=2, width=128, inner=256, blocks=10, block_kind="expand"),
    # 64-aligned 60+ FPS E2E 4K winners from Phase 4 native ceiling sweep
    "WSR-Exp64/64-B6": dict(p=2, width=64, inner=64, blocks=6, block_kind="expand"),
    "WSR-Exp64/128-B3": dict(p=2, width=64, inner=128, blocks=3, block_kind="expand"),
    "WSR-Exp64/128-B4": dict(p=2, width=64, inner=128, blocks=4, block_kind="expand"),
    "WSR-Exp64/128-B4-NoGate": dict(p=2, width=64, inner=128, blocks=4, block_kind="expand", gate="none"),
    "WSR-Exp64/128-B8": dict(p=2, width=64, inner=128, blocks=8, block_kind="expand"),
    "WSR-Exp128/128-B4": dict(p=2, width=128, inner=128, blocks=4, block_kind="expand"),
    "WSR-Exp128/192-B3": dict(p=2, width=128, inner=192, blocks=3, block_kind="expand"),
    "WSR-Exp128/192-B5": dict(p=2, width=128, inner=192, blocks=5, block_kind="expand"),
    "WSR-Exp128/256-B4": dict(p=2, width=128, inner=256, blocks=4, block_kind="expand"),
    "YB48/32-5": dict(p=2, width=48, inner=32, blocks=5, block_kind="conv", native_yuv=True),
    "YPU4-64": dict(p=4, width=64, inner=64, blocks=5, block_kind="conv", native_yuv=True),
}


def build_v2_model(
    arch: str,
    scales: tuple[int, ...] = (2,),
    *,
    edge_rep: bool = False,
    diff_rep: bool = True,
) -> nn.Module:
    if arch not in CANDIDATE_SPECS:
        raise ValueError(f"Unknown architecture '{arch}'. Available: {sorted(CANDIDATE_SPECS)}")
    spec = dict(CANDIDATE_SPECS[arch])
    if spec.get("kind") == "v1":
        return V1Wrapper(scales=scales, diff_rep=diff_rep)
    return AniResV2(name=arch, scales=scales, edge_rep=edge_rep, diff_rep=diff_rep, **spec)


def receptive_field_lr(model: nn.Module) -> tuple[int, int]:
    """Return (theoretical LR receptive field side, conservative per-side LR halo margin)."""
    if isinstance(model, V1Wrapper):
        # stem(3x3) + 5*3 convs(3x3) + head(3x3) = 17 3x3 layers
        layers = 1 + 5 * 3 + 1
        rf = 1 + 2 * layers
        return rf, layers
    assert isinstance(model, AniResV2)
    layers_per_block = {"conv": 3, "expand": 2, "partial": 2}[model.block_kind]
    coarse_layers = model.num_blocks * layers_per_block
    if model.pre_stem is None:
        coarse_layers += 1
    if model.head_kernel == 3:
        coarse_layers += 1
    rf_lr = model.p * (1 + 2 * coarse_layers)
    if model.pre_stem is not None:
        rf_lr += 2
    halo = max(rf_lr // 2, 1)
    return rf_lr, halo


def count_flops_and_params(
    model: nn.Module,
    lr_h: int,
    lr_w: int,
    scale: int = 2,
) -> dict[str, float]:
    """Exact direct-conv FLOPs (2 * MAC), folded params, and idealized FP16 body traffic (GB)."""
    folded = model.folded()
    n_lr = lr_h * lr_w
    flops = 0.0
    params = 0
    body_traffic_bytes = 0.0
    in_body = False

    def hook_fn(mod: nn.Conv2d, inp, out):
        nonlocal flops, params, body_traffic_bytes
        if not isinstance(out, torch.Tensor):
            return
        oh, ow = out.shape[-2], out.shape[-1]
        in_c = mod.in_channels
        out_c = mod.out_channels
        kh, kw = mod.kernel_size
        groups = mod.groups
        macs = oh * ow * out_c * (in_c // groups) * kh * kw
        flops += 2.0 * macs
        params += mod.weight.numel() + (mod.bias.numel() if mod.bias is not None else 0)
        if in_body:
            # Idealized read+write FP16 activation bytes
            body_traffic_bytes += 2.0 * oh * ow * (in_c + out_c)

    handles = []
    body_mods = set()
    if isinstance(folded, V1Wrapper):
        for blk in folded.net.body:
            for m in blk.body.modules():
                if isinstance(m, nn.Conv2d):
                    body_mods.add(m)
    elif isinstance(folded, AniResV2):
        for blk in folded.body:
            sub = blk.body if hasattr(blk, "body") else blk.spatial
            for m in sub.modules():
                if isinstance(m, nn.Conv2d):
                    body_mods.add(m)

    for m in folded.modules():
        if isinstance(m, nn.Conv2d):
            def _make_hook(is_body: bool):
                def _h(mod, inp, out):
                    nonlocal in_body
                    prev = in_body
                    in_body = is_body
                    hook_fn(mod, inp, out)
                    in_body = prev
                return _h
            handles.append(m.register_forward_hook(_make_hook(m in body_mods)))

    with torch.inference_mode():
        if isinstance(folded, AniResV2) and folded.native_yuv:
            y = torch.zeros(1, 1, lr_h, lr_w)
            uv = torch.zeros(1, 2, lr_h // 2, lr_w // 2)
            folded((y, uv), scale=scale)
        else:
            x = torch.zeros(1, 3, lr_h, lr_w)
            folded(x, scale=scale)

    for h in handles:
        h.remove()

    rf_lr, halo_lr = receptive_field_lr(model)
    return {
        "folded_params": params,
        "gflops": round(flops / 1e9, 2),
        "body_traffic_gb": round(body_traffic_bytes / 1e9, 3),
        "rf_lr": rf_lr,
        "halo_lr": halo_lr,
        "pixels_lr": n_lr,
    }
