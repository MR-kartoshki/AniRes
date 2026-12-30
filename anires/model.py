"""Spatial SM86 reference network with foldable training branches."""

import copy

import torch
from torch import nn
from torch.nn import functional as F


class RepConv(nn.Module):
    def __init__(self, width, diff_rep=False, cuda_kernels=False):
        super().__init__()
        self.dense = nn.Conv2d(width, width, 3, padding=1)
        self.point = nn.Conv2d(width, width, 1)
        self.register_buffer("identity", torch.eye(width)[:, :, None, None],
                             persistent=False)
        self.diff_rep = diff_rep
        self.cuda_kernels = cuda_kernels

    def _effective_params(self):
        # Differentiable structural reparameterization: folds dense + point + identity
        # into one 3x3 conv while keeping exact gradients to every training branch.
        weight = self.dense.weight + F.pad(self.point.weight + self.identity, (1,) * 4)
        bias = self.dense.bias + self.point.bias
        return weight, bias

    def forward(self, x, relu=False):
        if self.diff_rep or self.cuda_kernels:
            weight, bias = self._effective_params()
            if self.cuda_kernels and x.is_cuda and x.shape[1] == 32:
                from .cuda_train import sm86_conv3x3_c32
                return sm86_conv3x3_c32(x, weight, bias, relu=relu)
            out = F.conv2d(x, weight, bias, padding=1)
            return F.relu(out) if relu else out
        out = self.dense(x) + self.point(x) + x
        return F.relu(out) if relu else out

    @torch.no_grad()
    def fold(self):
        weight = self.dense.weight
        conv = nn.Conv2d(weight.shape[1], weight.shape[0], 3, padding=1,
                         device=weight.device, dtype=weight.dtype)
        conv.weight.copy_(weight + F.pad(self.point.weight + self.identity, (1,) * 4))
        conv.bias.copy_(self.dense.bias + self.point.bias)
        return conv


class Block(nn.Module):
    def __init__(self, width, gate, diff_rep=False, cuda_kernels=False):
        super().__init__()
        self.body = nn.Sequential(
            RepConv(width, diff_rep=diff_rep, cuda_kernels=cuda_kernels),
            nn.ReLU(),
            RepConv(width, diff_rep=diff_rep, cuda_kernels=cuda_kernels),
            nn.ReLU(),
            RepConv(width, diff_rep=diff_rep, cuda_kernels=cuda_kernels),
        )
        # Start each residual branch at zero despite its internal identity.
        last = self.body[-1]
        with torch.no_grad():
            last.dense.weight.copy_(-F.pad(last.identity, (1,) * 4))
            last.dense.bias.zero_()
            last.point.weight.zero_()
            last.point.bias.zero_()
        self.gate_kind = gate
        self.gate = nn.Conv2d(width, width, 1) if gate != "none" else None
        if self.gate is not None:
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
        self.cuda_kernels = cuda_kernels

    def forward(self, x):
        if self.cuda_kernels:
            # Fuse ReLU into conv0/conv1 and fuse conv2+residual+tanh-gate into one pass.
            h = self.body[0](x, relu=True)
            h = self.body[2](h, relu=True)
            if self.gate is not None and self.gate_kind == "tanh" and x.is_cuda and x.shape[1] == 32:
                from .cuda_train import sm86_block_end_tanh
                w2, b2 = self.body[4]._effective_params()
                return sm86_block_end_tanh(x, h, w2, b2, self.gate.weight, self.gate.bias)
            residual = self.body[4](h, relu=False)
        else:
            residual = self.body(x)
        output = x + residual
        if self.gate is None:
            return output
        projection = self.gate(residual)
        if self.gate_kind == "tanh":
            projection = 0.5 * projection.tanh()
        return output * (1 + projection)


class Head(nn.Module):
    def __init__(self, width, scale):
        super().__init__()
        self.residual = nn.Conv2d(width, 3 * scale**2, 3, padding=1)
        self.near = nn.Conv2d(3, 3 * scale**2, 3, padding=1, groups=3)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)
        nn.init.zeros_(self.near.bias)
        with torch.no_grad():
            self.near.weight.zero_()
            self.near.weight[:, 0, 1, 1] = 1
        self.shuffle = nn.PixelShuffle(scale)

    def forward(self, features, rgb):
        return self.shuffle(self.residual(features) + self.near(rgb))


class AniRes(nn.Module):
    def __init__(self, width=32, blocks=5, gate="tanh", scales=(2,),
                 diff_rep=False, cuda_kernels=False):
        super().__init__()
        if gate not in {"tanh", "linear", "none"}:
            raise ValueError(f"Unknown gate: {gate}")
        if not scales or not set(scales) <= {2, 3, 4}:
            raise ValueError("Expected one or more native scales from 2, 3 and 4")
        self.stem = nn.Sequential(nn.Conv2d(3, width, 3, padding=1), nn.ReLU())
        self.body = nn.Sequential(*(
            Block(width, gate, diff_rep=diff_rep, cuda_kernels=cuda_kernels)
            for _ in range(blocks)
        ))
        self.heads = nn.ModuleDict({str(scale): Head(width, scale) for scale in scales})

    def forward(self, rgb, scale=2):
        return self.heads[str(scale)](self.body(self.stem(rgb)), rgb)

    def folded(self):
        model = copy.deepcopy(self).eval()
        for block in model.body:
            for index, layer in enumerate(block.body):
                if isinstance(layer, RepConv):
                    block.body[index] = layer.fold()
        return model

    @classmethod
    def from_safetensors(cls, path, map_location="cpu"):
        """Load a folded AniRes model exported in standard .safetensors format."""
        from .safetensors_io import load_safetensors

        tensors, meta = load_safetensors(path, map_location=map_location)
        scale = int(meta.get("scale", 2))
        width = int(meta.get("width", 32))
        blocks = int(meta.get("blocks", 5))
        gate = meta.get("gate", "tanh")
        model = cls(width=width, blocks=blocks, gate=gate, scales=(scale,)).folded()
        model.load_state_dict(tensors, strict=True)
        return model.to(device=map_location).eval()


# Backward-compatible alias for legacy checkpoints and scripts
AnimeSR = AniRes
