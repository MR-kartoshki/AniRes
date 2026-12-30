"""Paired validation against the installed AnimeVideo-v3 FP16 engine."""
import argparse
from collections import defaultdict
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from .model import AniRes


def tiled(rgb, predict, scale, halo, tile=512):
    h, w = rgb.shape[-2:]
    extended = F.pad(rgb, (halo,) * 4, mode="reflect")
    output = rgb.new_empty((1, 3, h * scale, w * scale))
    margin = halo * scale
    for y in range(0, h, tile):
        th = min(tile, h-y)
        for x in range(0, w, tile):
            tw = min(tile, w-x)
            patch = extended[:, :, y:y+th+2*halo, x:x+tw+2*halo].contiguous()
            result = predict(patch)
            output[:, :, y*scale:(y+th)*scale, x*scale:(x+tw)*scale] = result[
                :, :, margin:margin+th*scale, margin:margin+tw*scale]
    return output


class AnimeVideoV3:
    def __init__(self, diagnostics, scale, plan_dir):
        import tensorrt as trt

        self.scale = scale
        model = f"realesr-animevideov3-x{scale}"
        plan = plan_dir / f"{model}-flex-fp16.plan"
        models = diagnostics / "models"
        for suffix, expected in json.loads(plan.with_suffix(".json").read_text()).items():
            file = (models / model).with_suffix(suffix)
            if hashlib.sha256(file.read_bytes()).hexdigest() != expected:
                raise RuntimeError(f"Baseline model mismatch: {file}")
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(plan.read_bytes())
        self.context = self.engine.create_execution_context()

    def __call__(self, rgb):
        return tiled(rgb, self.forward_tile, self.scale, 10)

    def forward_tile(self, rgb):
        bgr = rgb.flip(1).half().contiguous()
        h, w = bgr.shape[-2:]
        out = bgr.new_empty((1, 3, self.scale*h, self.scale*w))
        stream = torch.cuda.current_stream()
        if not (self.context.set_input_shape("data", tuple(bgr.shape))
                and self.context.set_tensor_address("data", bgr.data_ptr())
                and self.context.set_tensor_address("output", out.data_ptr())
                and self.context.execute_async_v3(stream.cuda_stream)):
            raise RuntimeError("Baseline enqueue failed")
        return out.flip(1).float()


def metrics(pred, ref):
    pred = (pred.clamp(0, 1) * 255).round() / 255
    rgb_error = pred - ref
    weights = pred.new_tensor([.2126, .7152, .0722]).view(1, 3, 1, 1)
    y = (ref * weights).sum(1)
    y_error = (rgb_error * weights).sum(1)
    edge = y.diff(dim=-1).abs() >= .045
    flat = y.diff(dim=-1).abs() <= .01
    derivative = y_error.diff(dim=-1).abs()
    def pool(x):
        return F.avg_pool2d(F.avg_pool2d(x[:, None], (1, 11), stride=1), (11, 1), stride=1)

    y_pred = y + y_error
    mu, mu_pred = pool(y), pool(y_pred)
    variance, variance_pred = pool(y.square()) - mu.square(), pool(y_pred.square()) - mu_pred.square()
    covariance = pool(y * y_pred) - mu * mu_pred
    ssim = ((2 * mu * mu_pred + .01**2) * (2 * covariance + .03**2)
            / ((mu.square() + mu_pred.square() + .01**2)
               * (variance + variance_pred + .03**2))).mean()
    return dict(y_ssim=float(ssim), rgb_psnr=float(-10 * rgb_error.square().mean().clamp_min(1e-12).log10()),
                y_psnr=float(-10 * y_error.square().mean().clamp_min(1e-12).log10()),
                edge_mae=float((derivative * edge).sum() / edge.sum().clamp_min(1)),
                flat_gradient_mae=float((derivative * flat).sum() / flat.sum().clamp_min(1)),
                chroma_mae=float((rgb_error - y_error[:, None]).abs().mean()))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--title", action="append", help="Limit validation to these titles")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scale", type=int, choices=(2, 3, 4), default=2)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--plan-dir", type=Path)
    parser.add_argument("--temporal", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--candidate-only", action="store_true", help="Use interpolation controls without TensorRT")
    parser.add_argument("--spandrel", action="append", nargs=2, metavar=("NAME", "CHECKPOINT"),
                        help="Include a local RGB model with a matching native scale")
    parser.add_argument("--diagnostics", type=Path,
                        default=None)
    args = parser.parse_args()
    files = sorted((args.pairs / str(args.scale) / args.split).glob("*/*.npz"))
    if args.title:
        files = [path for path in files if path.parent.name in args.title]
    if not files:
        parser.error("No validation pairs")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    device = torch.device(args.device)
    if device.type == "cpu" and not args.candidate_only:
        parser.error("TensorRT baselines require CUDA. Use --candidate-only for a CPU check.")
    if device.type == "cpu":
        torch.set_num_threads(3)
    candidates = {
        "nearest": lambda x: F.interpolate(x, scale_factor=args.scale, mode="nearest"),
        "bicubic": lambda x: F.interpolate(x, scale_factor=args.scale, mode="bicubic", align_corners=False),
    }
    if not args.candidate_only:
        candidates["animevideov3"] = AnimeVideoV3(
            args.diagnostics, args.scale, args.plan_dir or args.diagnostics / "inference-perf/tensorrt")
    if args.checkpoint:
        state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
        model = AniRes(scales=(args.scale,))
        model.load_state_dict(state["ema"])
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        model = model.folded().to(device=device, dtype=dtype)

        def predict(x):
            if max(x.shape[-2:]) <= 512:
                return model(x.to(dtype), args.scale).float()
            return tiled(x, lambda tile: model(tile.to(dtype), args.scale).float(), args.scale, 17)
        candidates["animesr"] = predict
    compared = {}
    if args.spandrel:
        from spandrel import ModelLoader

        for name, file in args.spandrel:
            if name in candidates or not re.fullmatch(r"[a-z0-9-]+", name):
                parser.error(f"Invalid or duplicate model name: {name}")
            path = Path(file)
            if path.suffix != ".safetensors":
                parser.error("Additional models must use safetensors")
            descriptor = ModelLoader(device=device).load_from_file(str(path))
            if (descriptor.scale, descriptor.input_channels, descriptor.output_channels) != (args.scale, 3, 3):
                parser.error(f"Unexpected channels/scale for {name}")
            descriptor.eval()
            candidates[name] = descriptor
            compared[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    by_mode = defaultdict(list)
    by_title = defaultdict(list)
    by_arm = defaultdict(list)
    paired_scenes = defaultdict(list)

    def image_tensor(array):
        return torch.from_numpy(array.copy()).to(device).permute(2, 0, 1)[None].float() / 255

    with (args.out / "metrics.jsonl").open("w", buffering=1) as log:
        for i, path in enumerate(files):
            with np.load(path) as sample:
                lr, hr = sample["lr"], sample["hr"]
                arm = int(sample["arm"])
            center = len(lr) // 2
            x, target = image_tensor(lr[center]), image_tensor(hr[center])
            border = 17 * args.scale
            region = (..., slice(border, -border), slice(border, -border))
            adjacent = args.temporal and len(lr) > 1
            if adjacent:
                earlier_x, earlier_target = image_tensor(lr[center-1]), image_tensor(hr[center-1])
                target_change = (target - earlier_target)[region]
                change = target_change.abs().amax(dim=1, keepdim=True)
                stable = F.max_pool2d(change, 5, stride=1, padding=2) < .035
            scores = {}
            if i < 12:
                Image.fromarray(hr[center]).save(args.out / f"{i:02}-reference.png")
            for name, predict in candidates.items():
                output = predict(x)
                result = metrics(output[region], target[region])
                if adjacent:
                    output_change = (output.clamp(0, 1) - predict(earlier_x).clamp(0, 1))[region]
                    result["static_temporal_mae"] = float(
                        ((output_change - target_change).abs() * stable).sum()
                        / (3 * stable.sum()).clamp_min(1))
                scores[name] = result
                by_mode[name].append(result)
                by_title[(path.parent.name, name)].append(result)
                by_arm[(arm, name)].append(result)
                log.write(json.dumps(dict(path=str(path), arm=arm, model=name, **result)) + "\n")
                if i < 12:
                    arr = (output[0].permute(1, 2, 0).clamp(0, 1)*255).round().byte()
                    Image.fromarray(arr.cpu().numpy()).save(args.out / f"{i:02}-{name}.png")
            if "animesr" in scores and "animevideov3" in scores:
                scene = path.stem.rsplit("-", 1)[0]
                paired_scenes[scene].append({
                    key: value - scores["animevideov3"][key]
                    for key, value in scores["animesr"].items()
                })

    def summarize(groups):
        return {str(name): {metric: float(np.mean([item[metric] for item in rows]))
                            for metric in rows[0] if all(metric in row for row in rows)}
                for name, rows in groups.items()}

    summary = {
        "patches": len(files), "overall": summarize(by_mode), "pretrained_model_sha256": compared,
        "by_title": summarize(by_title), "by_arm": summarize(by_arm),
    }
    if paired_scenes:
        scenes = list(summarize(paired_scenes).values())
        rng = np.random.default_rng(86)
        draws = rng.integers(len(scenes), size=(2000, len(scenes)))
        summary["scene_bootstrap"] = {}
        for metric in scenes[0]:
            data = np.array([row[metric] for row in scenes if metric in row])
            if len(data) == len(scenes):
                means = data[draws].mean(axis=1)
                summary["scene_bootstrap"][metric] = {
                    "scenes": len(data), "delta": float(data.mean()),
                    "ci95": np.quantile(means, [.025, .975]).tolist(),
                }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["overall"], indent=2))


if __name__ == "__main__":
    main()
