"""Pure-PyTorch official-weight LPIPS (VGG/AlexNet) and DISTS perceptual metrics.

Zero dependency on `lpips`, `DISTS_pytorch`, or `torchvision`, keeping compatibility
with bleeding-edge PyTorch / Python builds. Downloads and caches official pretrained
weights under `~/.cache/anires_metrics/`.
"""

from __future__ import annotations

from pathlib import Path
import urllib.request

import torch
from torch import nn
from torch.nn import functional as F

CACHE_DIR = Path.home() / ".cache" / "anires_metrics"

WEIGHT_URLS = {
    "vgg16.pth": "https://download.pytorch.org/models/vgg16-397923af.pth",
    "alexnet.pth": "https://download.pytorch.org/models/alexnet-owt-7be5be79.pth",
    "lpips_vgg_v01.pth": "https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/master/lpips/weights/v0.1/vgg.pth",
    "lpips_alex_v01.pth": "https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/master/lpips/weights/v0.1/alex.pth",
    "dists_weights.pt": "https://raw.githubusercontent.com/dingkeyan93/DISTS/master/DISTS_pytorch/weights.pt",
}


def _fetch_weight(name: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / name
    if path.exists() and path.stat().st_size > 1000:
        return path
    url = WEIGHT_URLS[name]
    tmp = path.with_suffix(path.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "AniRes-Metrics/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as fout:
        while True:
            buf = resp.read(1024 * 1024)
            if not buf:
                break
            fout.write(buf)
    tmp.replace(path)
    return path


def _normalize_tensor(x: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    norm = torch.sqrt(torch.sum(x * x, dim=1, keepdim=True) + eps)
    return x / norm


class _L2Pool2d(nn.Module):
    def __init__(self, channels: int, filter_size: int = 3, stride: int = 2) -> None:
        super().__init__()
        han = torch.tensor([0.5, 1.0, 0.5], dtype=torch.float32)
        k = han[:, None] * han[None, :]
        k = (k / k.sum())[None, None].repeat(channels, 1, 1, 1)
        self.register_buffer("kernel", k)
        self.pad = (filter_size - 1) // 2
        self.stride = stride
        self.channels = channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.conv2d(x * x, self.kernel.to(dtype=x.dtype), stride=self.stride, padding=self.pad, groups=self.channels)
        return torch.sqrt(y.clamp_min(1e-12))


def _make_vgg16_features() -> nn.Sequential:
    cfg = [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512, "M"]
    layers: list[nn.Module] = []
    in_ch = 3
    for v in cfg:
        if v == "M":
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        else:
            layers.append(nn.Conv2d(in_ch, int(v), kernel_size=3, padding=1))
            layers.append(nn.ReLU(inplace=False))
            in_ch = int(v)
    return nn.Sequential(*layers)


def _load_vgg16_state(model_feats: nn.Sequential) -> None:
    sd = torch.load(_fetch_weight("vgg16.pth"), map_location="cpu", weights_only=True)
    feat_sd = {k[len("features.") :]: v for k, v in sd.items() if k.startswith("features.")}
    model_feats.load_state_dict(feat_sd, strict=True)


def _make_alexnet_features() -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2),
        nn.ReLU(inplace=False),
        nn.MaxPool2d(kernel_size=3, stride=2),
        nn.Conv2d(64, 192, kernel_size=5, padding=2),
        nn.ReLU(inplace=False),
        nn.MaxPool2d(kernel_size=3, stride=2),
        nn.Conv2d(192, 384, kernel_size=3, padding=1),
        nn.ReLU(inplace=False),
        nn.Conv2d(384, 256, kernel_size=3, padding=1),
        nn.ReLU(inplace=False),
        nn.Conv2d(256, 256, kernel_size=3, padding=1),
        nn.ReLU(inplace=False),
        nn.MaxPool2d(kernel_size=3, stride=2),
    )


def _load_alexnet_state(model_feats: nn.Sequential) -> None:
    sd = torch.load(_fetch_weight("alexnet.pth"), map_location="cpu", weights_only=True)
    feat_sd = {k[len("features.") :]: v for k, v in sd.items() if k.startswith("features.")}
    model_feats.load_state_dict(feat_sd, strict=True)


class LPIPS(nn.Module):
    """Exact LPIPS v0.1 (`vgg` or `alex`) matching richzhang/PerceptualSimilarity."""

    def __init__(self, net: str = "vgg") -> None:
        super().__init__()
        self.net_name = net
        self.register_buffer("shift", torch.tensor([-0.030, -0.088, -0.188]).view(1, 3, 1, 1))
        self.register_buffer("scale", torch.tensor([0.458, 0.448, 0.450]).view(1, 3, 1, 1))

        if net == "vgg":
            feats = _make_vgg16_features()
            _load_vgg16_state(feats)
            self.slices = nn.ModuleList([feats[:4], feats[4:9], feats[9:16], feats[16:23], feats[23:30]])
            chs = [64, 128, 256, 512, 512]
            lin_sd = torch.load(_fetch_weight("lpips_vgg_v01.pth"), map_location="cpu", weights_only=True)
        elif net == "alex":
            feats = _make_alexnet_features()
            _load_alexnet_state(feats)
            self.slices = nn.ModuleList([feats[:2], feats[2:5], feats[5:8], feats[8:10], feats[10:12]])
            chs = [64, 192, 384, 256, 256]
            lin_sd = torch.load(_fetch_weight("lpips_alex_v01.pth"), map_location="cpu", weights_only=True)
        else:
            raise ValueError(f"Unsupported LPIPS net: {net}")

        self.lins = nn.ModuleList([nn.Conv2d(c, 1, 1, bias=False) for c in chs])
        for i, lin in enumerate(self.lins):
            key = f"lin{i}.model.1.weight"
            lin.weight.data.copy_(lin_sd[key])

        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def _extract(self, x_01: torch.Tensor) -> list[torch.Tensor]:
        # Input [0, 1] -> [-1, 1] -> LPIPS scaling layer
        x = (x_01 * 2.0 - 1.0 - self.shift) / self.scale
        outs = []
        h = x
        for sl in self.slices:
            h = sl(h)
            outs.append(_normalize_tensor(h))
        return outs

    @torch.inference_mode()
    def forward(self, pred_01: torch.Tensor, target_01: torch.Tensor) -> torch.Tensor:
        fp = self._extract(pred_01)
        ft = self._extract(target_01)
        val = pred_01.new_zeros(pred_01.shape[0])
        for a, b, lin in zip(fp, ft, self.lins):
            diff = (a - b).square()
            val = val + lin(diff).mean(dim=(1, 2, 3))
        return val


class DISTS(nn.Module):
    """Exact DISTS metric matching dingkeyan93/DISTS (L2-pooled VGG16 + official alpha/beta)."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        feats = _make_vgg16_features()
        _load_vgg16_state(feats)
        self.stage1 = nn.Sequential(*list(feats[:4]))
        self.stage2 = nn.Sequential(_L2Pool2d(64), *list(feats[5:9]))
        self.stage3 = nn.Sequential(_L2Pool2d(128), *list(feats[10:16]))
        self.stage4 = nn.Sequential(_L2Pool2d(256), *list(feats[17:23]))
        self.stage5 = nn.Sequential(_L2Pool2d(512), *list(feats[24:30]))

        w = torch.load(_fetch_weight("dists_weights.pt"), map_location="cpu", weights_only=True)
        self.register_buffer("alpha", w["alpha"].float())
        self.register_buffer("beta", w["beta"].float())
        self.chns = [3, 64, 128, 256, 512, 512]
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def _extract(self, x_01: torch.Tensor) -> list[torch.Tensor]:
        h = (x_01 - self.mean) / self.std
        f1 = self.stage1(h)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        f4 = self.stage4(f3)
        f5 = self.stage5(f4)
        return [x_01, f1, f2, f3, f4, f5]

    @torch.inference_mode()
    def forward(self, pred_01: torch.Tensor, target_01: torch.Tensor) -> torch.Tensor:
        fp = self._extract(pred_01)
        ft = self._extract(target_01)
        c1, c2 = 1e-6, 1e-6
        alpha = self.alpha / (self.alpha.sum() + self.beta.sum())
        beta = self.beta / (self.alpha.sum() + self.beta.sum())
        alpha_s = torch.split(alpha, self.chns, dim=1)
        beta_s = torch.split(beta, self.chns, dim=1)
        dist1 = pred_01.new_zeros(pred_01.shape[0])
        dist2 = pred_01.new_zeros(pred_01.shape[0])
        for a, b, al, be in zip(fp, ft, alpha_s, beta_s):
            mx = a.mean(dim=(2, 3), keepdim=True)
            my = b.mean(dim=(2, 3), keepdim=True)
            vx = (a * a).mean(dim=(2, 3), keepdim=True) - mx * mx
            vy = (b * b).mean(dim=(2, 3), keepdim=True) - my * my
            cxy = (a * b).mean(dim=(2, 3), keepdim=True) - mx * my
            s1 = (2.0 * mx * my + c1) / (mx * mx + my * my + c1)
            s2 = (2.0 * cxy + c2) / (vx + vy + c2)
            dist1 = dist1 + (al * s1).sum(dim=(1, 2, 3))
            dist2 = dist2 + (be * s2).sum(dim=(1, 2, 3))
        return 1.0 - (dist1 + dist2)


class PerceptualEvaluator:
    """Convenience wrapper scoring LPIPS-VGG, LPIPS-Alex, and DISTS (lower is better)."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.lpips_vgg = LPIPS("vgg").to(device)
        self.lpips_alex = LPIPS("alex").to(device)
        self.dists = DISTS().to(device)

    @torch.inference_mode()
    def score(self, pred_01: torch.Tensor, target_01: torch.Tensor, *, tile: int = 512) -> dict[str, float]:
        p = pred_01.to(self.device, dtype=torch.float32).clamp(0.0, 1.0)
        t = target_01.to(self.device, dtype=torch.float32).clamp(0.0, 1.0)
        _, _, h, w = p.shape
        if max(h, w) <= tile * 1.5:
            return {
                "lpips_vgg": float(self.lpips_vgg(p, t).mean().item()),
                "lpips_alex": float(self.lpips_alex(p, t).mean().item()),
                "dists": float(self.dists(p, t).mean().item()),
            }
        # Non-overlapping tile average for very large frames on 8 GB GPUs
        lv, la, ds, cnt = [], [], [], 0
        for y in range(0, h - tile // 2, tile):
            y1 = min(h, y + tile)
            y0 = max(0, y1 - tile)
            for x in range(0, w - tile // 2, tile):
                x1 = min(w, x + tile)
                x0 = max(0, x1 - tile)
                pc, tc = p[..., y0:y1, x0:x1], t[..., y0:y1, x0:x1]
                lv.append(float(self.lpips_vgg(pc, tc).mean().item()))
                la.append(float(self.lpips_alex(pc, tc).mean().item()))
                ds.append(float(self.dists(pc, tc).mean().item()))
                cnt += 1
        return {
            "lpips_vgg": sum(lv) / max(cnt, 1),
            "lpips_alex": sum(la) / max(cnt, 1),
            "dists": sum(ds) / max(cnt, 1),
        }
