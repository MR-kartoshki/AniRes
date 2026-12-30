"""Bounded spatial training pilot with resumable optimizer and EMA state."""
import argparse
import copy
from contextlib import closing, nullcontext
import hashlib
import json
import math
from pathlib import Path
import signal
import time

import numpy as np
import torch
from torch.nn import functional as F

from .model import AniRes
from .online_data import fast_online_batches, online_batches, online_groups


def fidelity_loss(pred, target):
    error = pred - target
    pixel = (error.square() + 1e-6).sqrt().mean()
    dx = error.diff(dim=-1)
    dy = error.diff(dim=-2)
    edge = (dx.abs().mean() + dy.abs().mean()) / 2
    low = F.avg_pool2d(error, 2)
    frequency = (error - F.interpolate(low, scale_factor=2, mode="nearest")).abs().mean()
    flat_x = target.diff(dim=-1).abs() < .02
    flat_y = target.diff(dim=-2).abs() < .02
    flat = ((dx.abs() * flat_x).mean() + (dy.abs() * flat_y).mean()) / 2
    return pixel + .10 * edge + .05 * frequency + .05 * flat


def load_batch(groups, scale, crop, batch, seed, device, temporal=False):
    rng = np.random.default_rng(seed)
    images, targets = [], []
    for _ in range(batch):
        # Weight anime titles equally and reserve one fifth of examples for illustrations.
        title = "pepper-carrot" if "pepper-carrot" in groups and rng.random() < .2 else rng.choice(
            [title for title in groups if title != "pepper-carrot"] or list(groups))
        path = rng.choice(groups[title])
        with np.load(path) as sample:
            lr, hr = sample["lr"], sample["hr"]
        i = int(rng.integers(len(lr)))
        y, x = rng.integers(lr.shape[1] - crop + 1, size=2)
        ids = [i, min(i + 1, len(lr) - 1) if i == 0 else i - 1] if temporal else [i]
        pair = [lr[ids, y:y+crop, x:x+crop],
                hr[ids, y*scale:(y+crop)*scale, x*scale:(x+crop)*scale]]
        turns = int(rng.integers(4))
        flip = rng.random() < .5
        for array, outputs in zip(pair, (images, targets)):
            array = np.rot90(array, turns, axes=(1, 2))
            outputs.append(array[:, :, ::-1] if flip else array)

    def transfer(arrays):
        stack = np.concatenate(arrays, axis=0)
        return torch.from_numpy(stack).to(device).permute(0, 3, 1, 2).float().div_(255)

    return transfer(images), transfer(targets)


def temporal_loss(pred, target):
    output_error = (pred[::2] - pred[1::2]) - (target[::2] - target[1::2])
    change = (target[::2] - target[1::2]).abs().amax(dim=1, keepdim=True)
    # With no verified flow, use identity correspondence only in stable neighborhoods.
    stable = F.max_pool2d(change, 5, stride=1, padding=2) < .035
    return (output_error.abs() * stable).sum() / (3 * stable.sum()).clamp_min(1)


@torch.inference_mode()
def validate(model, samples, scale, device, amp_dtype=torch.float16):
    by_title = {}
    for title, x, target in samples:
        x = x.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
            pred = model(x, scale).float().clamp_(0, 1)
        border = 17 * scale
        region = (..., slice(border, -border), slice(border, -border))
        mse = (pred[region] - target[region]).square().mean().clamp_min(1e-12)
        by_title.setdefault(title, []).append(float(-10 * mse.log10()))
    return {title: float(np.mean(values)) for title, values in by_title.items()}


def validation_samples(pairs, scale):
    output = []
    border = 17 * scale
    target = 6

    def _is_textured(hr_frame):
        inner = hr_frame[border:-border, border:-border].astype(np.float32)
        return inner.size > 0 and float(inner.std()) >= 0.255

    for group in sorted((pairs / str(scale) / "val").glob("*")):
        files = sorted(group.glob("*.npz"))
        if not files:
            continue
        rng = np.random.default_rng(907)
        # Preserve the original draw so textured groups keep exact continuity.
        initial = list(rng.choice(files, min(target, len(files)), replace=False))
        initial_set = set(initial)
        remaining = [f for f in files if f not in initial_set]
        if remaining:
            rng.shuffle(remaining)
        selected = []
        skipped_flat = []
        for file in initial + remaining:
            if len(selected) >= min(target, len(files)):
                break
            with np.load(file) as data:
                hr_frames = data["hr"]
                hr_frame = hr_frames[len(hr_frames)//2]
                lr_frames = data["lr"]
                lr_frame = lr_frames[len(lr_frames)//2]
            item = (
                group.name,
                torch.from_numpy(lr_frame.copy()).permute(2, 0, 1)[None].float().div_(255),
                torch.from_numpy(hr_frame.copy()).permute(2, 0, 1)[None].float().div_(255),
            )
            if _is_textured(hr_frame):
                selected.append(item)
            else:
                skipped_flat.append(item)
        if len(selected) < min(target, len(files)):
            selected.extend(skipped_flat[:min(target, len(files)) - len(selected)])
        output.extend(selected)
    return output


def _build_scheduler(optimizer, total_steps, warmup_steps, eta_min=1e-6):
    if warmup_steps <= 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total_steps, eta_min=eta_min)
    base_lr = optimizer.param_groups[0]["lr"]
    min_ratio = eta_min / max(base_lr, 1e-12)

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _save_checkpoint(checkpoint, raw_model, ema, optimizer, schedule, scaler, config, step):
    temp = checkpoint.with_suffix(".tmp")
    opt_sd = copy.deepcopy(optimizer.state_dict())
    for group in opt_sd["param_groups"]:
        if torch.is_tensor(group.get("lr")):
            group["lr"] = float(group["lr"].item())
        group["capturable"] = False
    torch.save(dict(model=raw_model.state_dict(), ema=ema.state_dict(),
                    optimizer=opt_sd, schedule=schedule.state_dict(),
                    scaler=scaler.state_dict(), config=config, step=step), temp)
    temp.replace(checkpoint)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=None)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--corpus-root", type=Path, default=Path("."))
    parser.add_argument("--corpus-qc", type=Path, default=None)
    parser.add_argument("--until", type=int)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--crop", type=int, default=64)
    parser.add_argument("--scale", type=int, choices=(2, 3, 4), default=2)
    parser.add_argument("--accumulate", type=int, default=1)
    parser.add_argument("--seed", type=int, default=86)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--initialize", type=Path)
    parser.add_argument("--temporal-weight", type=float, default=0.)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--amp-dtype", choices=("bf16", "fp16"), default=None)
    parser.add_argument("--compile", action="store_true", help="Compile model and loss with torch.compile")
    parser.add_argument("--compile-mode", choices=("default", "reduce-overhead", "max-autotune-no-cudagraphs"),
                        default="default")
    parser.add_argument("--fused-loss", action="store_true", help="Use custom SM86 Triton fused fidelity loss")
    parser.add_argument("--diff-rep", action="store_true",
                        help="Use differentiable structural reparameterization for RepConv")
    parser.add_argument("--cuda-kernels", action="store_true",
                        help="Use native SM86 WMMA CUDA training kernels (implies --diff-rep)")
    parser.add_argument("--cuda-graph", action="store_true",
                        help="Capture full training step in a CUDA Graph (requires --accumulate 1, BF16)")
    parser.add_argument("--copy-stream", action="store_true",
                        help="Overlap H2D batch copy and cast with GPU compute on a dedicated stream")
    parser.add_argument("--tiled-codec", action="store_true",
                        help="Pack independent crops into 4x4 mega-frames for intra-only ffmpeg")
    parser.add_argument("--super-batch", type=int, default=0,
                        help="Degrade super-batches of this many crops per ffmpeg call (split into --batch)")
    parser.add_argument("--fast-decode", action="store_true",
                        help="Use libturbojpeg for fast JPEG decoding in online workers")
    parser.add_argument("--deterministic", action="store_true", help="Force deterministic cuDNN kernels")
    parser.add_argument("--validate-every", type=int, default=0)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--validation-pairs", type=Path)
    parser.add_argument("--online-manifest", type=Path, action="append",
                        help="Draw fresh training pairs from one or more HR manifests")
    parser.add_argument("--fast-online", action="store_true",
                        help="Use multiprocess batched intra-only online loader")
    parser.add_argument("--data-workers", type=int, default=4, help="CPU workers for on-the-fly degradation")
    parser.add_argument("--crops-per-image", type=int, default=4,
                        help="Crops extracted per decoded HR image in fast online mode")
    parser.add_argument("--prefetch", type=int, default=8, help="Queued batches for fast online mode")
    parser.add_argument("--max-pixels", type=int, default=36_000_000,
                        help="Skip extreme oversized source images above this pixel count (0 disables)")
    parser.add_argument("--train-title", action="append", help="Limit training to these titles")
    args = parser.parse_args()
    until = args.until if args.until is not None else args.steps
    if not 0 < until <= args.steps or min(args.batch, args.accumulate) < 1 or args.crop < 2 or args.crop % 2:
        parser.error("Expected positive batch/accumulation, even crops and 0 < until <= steps")
    if args.steps >= 10_000 and not args.resume:
        from .corpus_gate import audit

        corpus = audit(args.corpus_root, args.corpus_qc)
        if not corpus["qualified"]:
            parser.error(f'Major stage requires {corpus["minimum_frames"]:,} distinct CT102 HR frames '
                         f'and {corpus["minimum_sequences"]:,} usable sequences. '
                         f'Current corpus has {corpus["distinct_hr_frames"]:,} frames and '
                         f'{corpus["temporal_sequences"]:,} sequences.')
    snapshot = args.run / "dataset.txt"
    manifest = args.pairs.parent / "illustrations.jsonl"
    if manifest.exists():
        gate_path = args.pairs.parent / "illus" / "GATE.json"
        gate = json.loads(gate_path.read_text()) if gate_path.exists() else {}
        if gate.get("status") != "pass" or gate.get("ts", 0) < manifest.stat().st_mtime:
            parser.error("illustration dataset gate failed or stale; "
                         "run python3 -m animesr.illus_finalize before training")
    online_snapshot = args.run / "online-dataset.jsonl"
    online = bool(args.online_manifest) or (args.resume and online_snapshot.exists())
    if args.fast_online and not online:
        parser.error("--fast-online requires --online-manifest")
    if args.fast_online and args.temporal_weight:
        parser.error("--fast-online only supports spatial training (--temporal-weight 0)")
    groups = {}
    dataset = hashlib.sha256()
    if online:
        if args.data_workers < 1:
            parser.error("--data-workers must be positive")
        if args.resume:
            rows = [json.loads(row) for row in online_snapshot.read_text().splitlines()]
        else:
            rows = []
            for mpath in args.online_manifest:
                rows.extend(json.loads(row) for row in mpath.read_text().splitlines())
        groups = online_groups(rows, args.scale, args.crop, args.train_title,
                               max_pixels=args.max_pixels)
        if not groups:
            parser.error("No eligible HR training sequences for this scale and crop")
        rows = [row for group in groups.values() for row in group]
        dataset_bytes = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode()
        dataset.update(dataset_bytes)
        dataset_size = len(rows)
    else:
        if args.resume and snapshot.exists():
            files = [args.pairs / name for name in snapshot.read_text().splitlines()]
        else:
            files = sorted((args.pairs / str(args.scale) / "train").glob("*/*.npz"))
            if args.train_title:
                files = [path for path in files if path.parent.name in args.train_title]
        if not files:
            parser.error("No prepared training pairs")
        for path in files:
            groups.setdefault(path.parent.name, []).append(str(path))
            dataset.update(str(path.relative_to(args.pairs)).encode())
            dataset.update(hashlib.sha256(path.read_bytes()).digest())
        dataset_size = len(files)

    excluded = {"resume", "until", "run", "pairs", "initialize", "temporal_weight", "lr",
                "device", "validate_every", "validation_pairs", "train_title",
                "corpus_root", "corpus_qc", "online_manifest", "data_workers",
                "amp_dtype", "compile", "compile_mode", "fused_loss", "diff_rep",
                "cuda_kernels", "cuda_graph", "copy_stream",
                "tiled_codec", "super_batch", "fast_decode", "deterministic", "checkpoint_every", "log_every",
                "fast_online", "crops_per_image", "prefetch", "max_pixels", "warmup_steps"}
    config = {key: value for key, value in vars(args).items() if key not in excluded}
    if args.temporal_weight:
        config["temporal_weight"] = args.temporal_weight
    if args.lr != 2e-4:
        config["lr"] = args.lr
    if args.warmup_steps:
        config["warmup_steps"] = args.warmup_steps
    if args.initialize:
        config["initialize_sha256"] = hashlib.sha256(args.initialize.read_bytes()).hexdigest()
    if args.device != "cuda":
        config["device"] = args.device
    config.update(dataset_sha256=dataset.hexdigest())
    if online:
        config.update(degradation="online-fast-v1" if args.fast_online else "online-v1",
                      source_sequences=dataset_size)
    else:
        config["pairs"] = dataset_size

    args.run.mkdir(parents=True, exist_ok=args.resume)
    checkpoint = args.run / "latest.pt"
    best_checkpoint = args.run / "best.pt"
    device = torch.device(args.device)
    use_cuda = device.type == "cuda"
    if args.amp_dtype is None:
        amp_name = "bf16" if (use_cuda and torch.cuda.is_bf16_supported()) else "fp16"
    else:
        amp_name = args.amp_dtype
    amp_dtype = torch.bfloat16 if amp_name == "bf16" else torch.float16
    use_scaler = use_cuda and amp_name == "fp16"

    if not use_cuda:
        torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    if use_cuda and not args.deterministic:
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    def _handle_sigterm(signum, frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _handle_sigterm)

    use_cuda_kernels = bool(args.cuda_kernels and use_cuda)
    use_diff_rep = bool(args.diff_rep or use_cuda_kernels)
    raw_model = AniRes(
        scales=(args.scale,),
        diff_rep=use_diff_rep,
        cuda_kernels=use_cuda_kernels,
    ).to(device, memory_format=torch.channels_last)
    if args.initialize and not args.resume:
        initial = torch.load(args.initialize, map_location=device, weights_only=True)
        weights = initial["ema"]
        if int(initial["config"]["scale"]) == args.scale:
            raw_model.load_state_dict(weights)
        else:
            body = {name: weight for name, weight in weights.items() if not name.startswith("heads.")}
            missing, unexpected = raw_model.load_state_dict(body, strict=False)
            if set(missing) != {name for name in raw_model.state_dict() if name.startswith("heads.")} or unexpected:
                raise RuntimeError("The initial checkpoint backbone does not match")
    ema = copy.deepcopy(raw_model).eval().requires_grad_(False)
    use_cudagraph = bool(args.cuda_graph and use_cuda and not use_scaler
                         and args.accumulate == 1 and not args.temporal_weight)
    optimizer = torch.optim.AdamW(raw_model.parameters(), lr=args.lr, betas=(.9, .99),
                                  weight_decay=0, fused=use_cuda, capturable=use_cudagraph)
    schedule = _build_scheduler(optimizer, args.steps, args.warmup_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    start = 0
    if args.resume:
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        if state["config"] != config:
            raise ValueError("Checkpoint training settings or dataset have changed")
        raw_model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        scaler.load_state_dict(state["scaler"])
        start = state["step"]
    else:
        (args.run / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        if online:
            online_snapshot.write_bytes(dataset_bytes)
        else:
            snapshot.write_text("\n".join(str(path.relative_to(args.pairs)) for path in files) + "\n")

    if use_cudagraph:
        for group in optimizer.param_groups:
            group["capturable"] = True
            group["lr"] = torch.tensor(float(group["lr"]), device=device, dtype=torch.float32)

    model = torch.compile(raw_model, mode=args.compile_mode) if (args.compile and use_cuda and not use_cuda_kernels) else raw_model
    if args.fused_loss and use_cuda:
        from .triton_ops import fused_fidelity_loss
        loss_fn = fused_fidelity_loss
    else:
        loss_fn = torch.compile(fidelity_loss, mode="default") if (args.compile and use_cuda) else fidelity_loss
    raw_params = list(raw_model.parameters())
    ema_params = list(ema.parameters())

    initial_free = None
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
        initial_free = torch.cuda.mem_get_info()[0] / 2**20
    validation = validation_samples(args.validation_pairs or args.pairs, args.scale) if args.validate_every else []
    if args.validate_every and not validation:
        raise ValueError("No validation patches for the learning curve")
    validation_path = args.run / "learning-curve.jsonl"
    best_psnr = -1.0
    if validation_path.exists() and start > 0:
        for line in validation_path.read_text().splitlines():
            rec = json.loads(line)
            scores = rec["rgb_psnr"]
            if scores:
                mean_score = float(np.mean(list(scores.values())))
                if mean_score > best_psnr:
                    best_psnr = mean_score
    if validation and start == 0:
        scores = validate(ema, validation, args.scale, device, amp_dtype)
        validation_path.write_text(json.dumps({"step": 0, "rgb_psnr": scores}) + "\n")
        best_psnr = float(np.mean(list(scores.values())))
        print(json.dumps({"step": 0, "val_psnr": scores, "val_mean": best_psnr,
                          "amp": amp_name, "compile": args.compile,
                          "source_sequences": dataset_size if online else None,
                          "titles": {k: len(v) for k, v in groups.items()}}), flush=True)

    # Start online workers after initial validation so GPU eval is unaffected.
    steps_iter = ((index, micro) for index in range(start, until) for micro in range(args.accumulate))
    if online and args.fast_online:
        stream = closing(fast_online_batches(
            groups, args.corpus_root, args.scale, args.crop, args.batch,
            args.seed, args.data_workers, crops_per_image=args.crops_per_image,
            prefetch=args.prefetch, start_step=start * args.accumulate,
            tiled_codec=args.tiled_codec, fast_decode=args.fast_decode,
            super_batch=args.super_batch))
    elif online:
        stream = closing(online_batches(
            groups, args.corpus_root, args.scale, args.crop, args.batch,
            args.seed, args.data_workers, bool(args.temporal_weight), steps_iter))
    else:
        stream = nullcontext()

    block_start = time.perf_counter()
    data_time = 0.
    inv_255 = 1.0 / 255.0
    use_copy_stream = bool(args.copy_stream and online and use_cuda)
    copy_stream = torch.cuda.Stream(device=device) if use_copy_stream else None

    def stage_batch(lr_u8, hr_u8):
        if use_copy_stream:
            with torch.cuda.stream(copy_stream):
                lr_d = lr_u8.to(device, non_blocking=True).to(
                    memory_format=torch.channels_last, dtype=amp_dtype).mul_(inv_255)
                hr_d = hr_u8.to(device, non_blocking=True).to(
                    memory_format=torch.channels_last, dtype=torch.float32).mul_(inv_255)
            return lr_d, hr_d
        lr_d = lr_u8.to(device, non_blocking=True)
        hr_d = hr_u8.to(device, non_blocking=True)
        if use_cuda:
            lr_d = lr_d.to(memory_format=torch.channels_last, dtype=amp_dtype).mul_(inv_255)
            hr_d = hr_d.to(memory_format=torch.channels_last, dtype=torch.float32).mul_(inv_255)
        else:
            lr_d = lr_d.float().mul_(inv_255)
            hr_d = hr_d.float().mul_(inv_255)
        return lr_d, hr_d

    with stream as batches, (args.run / "steps.jsonl").open("a", buffering=1) as log:
        prefetched = None
        if use_copy_stream:
            prefetched = stage_batch(*next(batches))
        cg_graph = None
        cg_lr = cg_hr = cg_loss = cg_norm = None
        cg_step_fn = None
        if use_cudagraph:
            cg_lr = torch.empty((args.batch, 3, args.crop, args.crop), device=device,
                                dtype=amp_dtype, memory_format=torch.channels_last)
            cg_hr = torch.empty((args.batch, 3, args.crop * args.scale, args.crop * args.scale),
                                device=device, dtype=torch.float32, memory_format=torch.channels_last)

            def _cg_body():
                optimizer.zero_grad(set_to_none=False)
                with torch.autocast(device.type, dtype=amp_dtype, enabled=use_cuda):
                    prediction = model(cg_lr, args.scale)
                loss = loss_fn(prediction.float(), cg_hr)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(raw_params, 1.)
                optimizer.step()
                with torch.no_grad():
                    torch._foreach_lerp_(ema_params, raw_params, .001)
                return loss.detach(), norm

            cg_step_fn = _cg_body
        for index in range(start, until):
            if use_cudagraph:
                data_start = time.perf_counter()
                if use_copy_stream:
                    cur_stream = torch.cuda.current_stream(device)
                    cur_stream.wait_stream(copy_stream)
                    lr, hr = prefetched
                    lr.record_stream(cur_stream)
                    hr.record_stream(cur_stream)
                    if index < until - 1:
                        prefetched = stage_batch(*next(batches))
                elif online:
                    lr, hr = stage_batch(*next(batches))
                else:
                    lr, hr = load_batch(groups, args.scale, args.crop, args.batch,
                                        (args.seed, index, 0), device, temporal=False)
                data_time += time.perf_counter() - data_start
                cg_lr.copy_(lr)
                cg_hr.copy_(hr)
                if cg_graph is None:
                    # Capture after a couple warmup steps so allocator/scratch buffers stabilize.
                    if index - start < 3:
                        cg_loss, norm = cg_step_fn()
                        running_loss = cg_loss
                    else:
                        s_cap = torch.cuda.Stream(device=device)
                        s_cap.wait_stream(torch.cuda.current_stream(device))
                        with torch.cuda.stream(s_cap):
                            for _ in range(3):
                                cg_step_fn()
                        torch.cuda.current_stream(device).wait_stream(s_cap)
                        torch.cuda.synchronize(device)
                        cg_graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(cg_graph):
                            cg_loss, cg_norm = cg_step_fn()
                        cg_graph.replay()
                        running_loss = cg_loss
                        norm = cg_norm
                else:
                    cg_graph.replay()
                    running_loss = cg_loss
                    norm = cg_norm
                # Remember tensor LR pointer in case LambdaLR replaces or fills it.
                cur_lr_t = optimizer.param_groups[0]["lr"]
                schedule.step()
                if optimizer.param_groups[0]["lr"] is not cur_lr_t:
                    val = float(optimizer.param_groups[0]["lr"])
                    cur_lr_t.fill_(val)
                    optimizer.param_groups[0]["lr"] = cur_lr_t
            else:
                optimizer.zero_grad(set_to_none=True)
                running_loss = torch.zeros((), device=device)
                for micro in range(args.accumulate):
                    data_start = time.perf_counter()
                    if use_copy_stream:
                        cur_stream = torch.cuda.current_stream(device)
                        cur_stream.wait_stream(copy_stream)
                        lr, hr = prefetched
                        lr.record_stream(cur_stream)
                        hr.record_stream(cur_stream)
                        if not (index == until - 1 and micro == args.accumulate - 1):
                            prefetched = stage_batch(*next(batches))
                    elif online:
                        lr, hr = stage_batch(*next(batches))
                    else:
                        lr, hr = load_batch(groups, args.scale, args.crop, args.batch,
                                            (args.seed, index, micro), device,
                                            temporal=bool(args.temporal_weight))
                    data_time += time.perf_counter() - data_start
                    with torch.autocast(device.type, dtype=amp_dtype, enabled=use_cuda):
                        prediction = model(lr, args.scale)
                    prediction = prediction.float()
                    loss = loss_fn(prediction, hr)
                    if args.temporal_weight:
                        loss = loss + args.temporal_weight * temporal_loss(prediction, hr)
                    running_loss += loss.detach() / args.accumulate
                    if use_scaler:
                        scaler.scale(loss / args.accumulate).backward()
                    else:
                        (loss / args.accumulate).backward()
                if use_scaler:
                    scaler.unscale_(optimizer)
                    norm = torch.nn.utils.clip_grad_norm_(raw_params, 1.)
                    old_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= old_scale:
                        schedule.step()
                        with torch.no_grad():
                            torch._foreach_lerp_(ema_params, raw_params, .001)
                else:
                    norm = torch.nn.utils.clip_grad_norm_(raw_params, 1.)
                    optimizer.step()
                    schedule.step()
                    with torch.no_grad():
                        torch._foreach_lerp_(ema_params, raw_params, .001)
            step = index + 1
            if step % args.log_every == 0 or step == until:
                loss_val = float(running_loss.item())
                if not math.isfinite(loss_val):
                    raise RuntimeError(f"Nonfinite loss at step {step}: {loss_val}")
                elapsed = time.perf_counter() - block_start
                done = step - start
                crops_per_s = (done * args.batch * args.accumulate) / max(elapsed, 1e-6)
                item = dict(step=step, loss=loss_val, grad_norm=float(norm.item()),
                            lr=float(optimizer.param_groups[0]["lr"]),
                            amp_scale=float(scaler.get_scale()) if use_scaler else 1.0,
                            seconds=elapsed, data_seconds=data_time,
                            steps_since_resume=done, crops_per_s=round(crops_per_s, 1),
                            peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20 if use_cuda else None,
                            initial_free_mib=initial_free)
                print(json.dumps(item), flush=True)
                log.write(json.dumps(item) + "\n")
            if validation and (step % args.validate_every == 0 or step == until):
                scores = validate(ema, validation, args.scale, device, amp_dtype)
                mean_score = float(np.mean(list(scores.values())))
                with validation_path.open("a") as val_log:
                    val_log.write(json.dumps({"step": step, "rgb_psnr": scores,
                                              "mean_psnr": mean_score}) + "\n")
                print(json.dumps({"step": step, "val_psnr": scores, "val_mean": mean_score}), flush=True)
                if mean_score > best_psnr:
                    best_psnr = mean_score
                    _save_checkpoint(best_checkpoint, raw_model, ema, optimizer,
                                     schedule, scaler, config, step)
            if step % args.checkpoint_every == 0 or step == until:
                _save_checkpoint(checkpoint, raw_model, ema, optimizer,
                                 schedule, scaler, config, step)


if __name__ == "__main__":
    main()
