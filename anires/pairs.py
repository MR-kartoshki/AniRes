"""Generate reproducible native-scale patches with sequence-consistent codec damage."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageFilter


def codec_roundtrip(frames, rng, severe):
    n, h, w, _ = frames.shape
    codec = rng.choice(["libx264", "libx265", "libsvtav1"], p=[.6, .3, .1])
    pixel_format = "yuv420p10le" if rng.random() < .25 else "yuv420p"
    crf = int(rng.integers(30, 42) if severe else rng.integers(15, 29))
    options = {
        "libx264": ["-preset", "veryfast"],
        "libx265": ["-preset", "ultrafast", "-x265-params", "pools=none:frame-threads=1:log-level=error"],
        "libsvtav1": ["-preset", "12", "-svtav1-params", "lp=1"],
    }
    ffmpeg = ["ffmpeg", "-v", "error", "-filter_threads", "1"]
    # Pipe encode straight into decode so the two processes overlap instead of
    # serializing; codec semantics per frame are unchanged.
    encoder = subprocess.Popen([
        *ffmpeg, "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{w}x{h}",
        "-framerate", "24", "-i", "-", "-an", "-vf",
        "scale=out_color_matrix=bt709:out_range=tv,format=" + pixel_format,
        "-colorspace", "bt709", "-color_range", "tv", "-color_primaries", "bt709",
        "-color_trc", "bt709", "-chroma_sample_location", "left",
        "-c:v", codec, "-threads", "1", *options[codec], "-crf", str(crf),
        "-f", "matroska", "-",
    ], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    encoder.stdin.write(frames.tobytes())
    encoder.stdin.close()
    decoder = subprocess.Popen([
        *ffmpeg, "-threads", "1", "-i", "-", "-vf",
        "scale=in_color_matrix=bt709:in_range=tv:out_range=pc,format=rgb24",
        "-threads", "1", "-f", "rawvideo", "-",
    ], stdin=encoder.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    encoder.stdout.close()
    decoded_raw, decoder_err = decoder.communicate()
    encoder_err = encoder.stderr.read()
    encoder.wait()
    if encoder.returncode:
        raise RuntimeError(f"{codec} encode failed: {encoder_err.decode()}")
    if decoder.returncode:
        raise RuntimeError(f"{codec} decode failed: {decoder_err.decode()}")
    return np.frombuffer(decoded_raw, np.uint8).reshape(n, h, w, 3)


def codec_roundtrip_batch(frames, codec, pixel_format, crf):
    """Intra-only batched roundtrip for independent spatial crops (no cross-crop bleed)."""
    n, h, w, _ = frames.shape
    options = {
        "libx264": ["-preset", "veryfast", "-g", "1"],
        "libx265": ["-preset", "ultrafast", "-g", "1", "-x265-params",
                    "keyint=1:min-keyint=1:pools=none:frame-threads=1:log-level=error"],
        "libsvtav1": ["-preset", "12", "-g", "1", "-svtav1-params", "lp=1"],
    }
    if codec not in options:
        raise ValueError(f"Unsupported codec: {codec}")
    ffmpeg = ["ffmpeg", "-v", "error", "-filter_threads", "1"]
    encoder = subprocess.Popen([
        *ffmpeg, "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{w}x{h}",
        "-framerate", "24", "-i", "-", "-an", "-vf",
        "scale=out_color_matrix=bt709:out_range=tv,format=" + pixel_format,
        "-colorspace", "bt709", "-color_range", "tv", "-color_primaries", "bt709",
        "-color_trc", "bt709", "-chroma_sample_location", "left",
        "-c:v", codec, "-threads", "1", *options[codec], "-crf", str(int(crf)),
        "-f", "matroska", "-",
    ], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    decoder = subprocess.Popen([
        *ffmpeg, "-threads", "1", "-i", "-", "-vf",
        "scale=in_color_matrix=bt709:in_range=tv:out_range=pc,format=rgb24",
        "-threads", "1", "-f", "rawvideo", "-",
    ], stdin=encoder.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    encoder.stdout.close()
    raw = frames.tobytes()
    # Close stdin cleanly after piping; avoid deadlock by feeding in chunks only if huge,
    # while small spatial crop batches fit in pipe buffers and close quickly.
    try:
        encoder.stdin.write(raw)
        encoder.stdin.close()
    except BrokenPipeError:
        pass
    decoded_raw, decoder_err = decoder.communicate()
    encoder_err = encoder.stderr.read()
    encoder.wait()
    if encoder.returncode:
        raise RuntimeError(f"{codec} batch encode failed: {encoder_err.decode()}")
    if decoder.returncode:
        raise RuntimeError(f"{codec} batch decode failed: {decoder_err.decode()}")
    expected = n * h * w * 3
    if len(decoded_raw) != expected:
        raise RuntimeError(f"{codec} batch decode size mismatch: {len(decoded_raw)} != {expected}")
    return np.frombuffer(decoded_raw, np.uint8).reshape(n, h, w, 3)


def codec_roundtrip_tiled(frames, codec, pixel_format, crf, grid=4):
    """Pack up to grid*grid independent crops per mega-frame for intra-only ffmpeg.

    When tile height/width are multiples of 16 (and ideally 64 for HEVC/AV1), tile
    borders align cleanly to coding blocks under -g 1 with zero cross-crop bleed.
    """
    n, h, w, _ = frames.shape
    per_frame = grid * grid
    if n <= 1:
        return codec_roundtrip_batch(frames, codec, pixel_format, crf)
    m = (n + per_frame - 1) // per_frame
    mega = np.zeros((m, grid * h, grid * w, 3), dtype=np.uint8)
    for i in range(n):
        fi = i // per_frame
        rem = i % per_frame
        r = rem // grid
        c = rem % grid
        mega[fi, r * h:(r + 1) * h, c * w:(c + 1) * w] = frames[i]
    decoded_mega = codec_roundtrip_batch(mega, codec, pixel_format, crf)
    out = np.empty_like(frames)
    for i in range(n):
        fi = i // per_frame
        rem = i % per_frame
        r = rem // grid
        c = rem % grid
        out[i] = decoded_mega[fi, r * h:(r + 1) * h, c * w:(c + 1) * w]
    return out


def degrade_spatial_batch(hr_list, scale, rng, max_codec_group=256, tiled_codec=False, prod_degrade=False):
    """Degrade N independent HR spatial crops with batched intra-only codec encoding.

    Returns (lr_array, hr_array) shaped (N, C_h, C_w, 3) and (N, C_h*scale, C_w*scale, 3)
    in uint8 after stripping the 16-pixel LR halo and applying random dihedral flips.
    """
    n = len(hr_list)
    if not n:
        raise ValueError("Empty batch")
    h, w, _ = hr_list[0].shape
    lr_size = (w // scale, h // scale)
    lr_buf = np.empty((n, lr_size[1], lr_size[0], 3), dtype=np.uint8)
    if prod_degrade:
        kernels = (Image.Resampling.BOX, Image.Resampling.BILINEAR, Image.Resampling.BICUBIC, Image.Resampling.LANCZOS)
        arm_probs = [.12, .58, .20, .10]
    else:
        kernels = (Image.Resampling.BOX, Image.Resampling.BICUBIC, Image.Resampling.LANCZOS)
        arm_probs = [.15, .45, .30, .10]
    arms = rng.choice(4, size=n, p=arm_probs)
    moderate_idx = []
    severe_idx = []

    for i, frame in enumerate(hr_list):
        arm = int(arms[i])
        kernel = kernels[int(rng.integers(len(kernels)))]
        img = Image.fromarray(frame)
        if arm in (1, 2):
            if prod_degrade:
                blur = rng.uniform(0, .45 if arm == 1 else .9) * scale
            else:
                blur = rng.uniform(0, .8 if arm == 1 else 1.2) * scale
            if blur:
                img = img.filter(ImageFilter.GaussianBlur(blur))
        if prod_degrade and arm == 1 and rng.random() < .25:
            pct = int(rng.integers(40, 111))
            img = img.filter(ImageFilter.UnsharpMask(radius=1.0, percent=pct, threshold=3))
        img = img.resize(lr_size, kernel)
        if arm == 2:
            factor = rng.uniform(.65, 1)
            mid = (max(2, round(lr_size[0] * factor)), max(2, round(lr_size[1] * factor)))
            img = img.resize(mid, Image.Resampling.BILINEAR)
            img = img.resize(lr_size, Image.Resampling.BICUBIC)
        lr = np.asarray(img)
        if arm == 2 and rng.random() < .35:
            bits = int(rng.integers(5, 8))
            lr = lr >> (8 - bits) << (8 - bits)
        lr_buf[i] = lr
        if arm == 1:
            moderate_idx.append(i)
        elif arm == 2:
            severe_idx.append(i)

    # Group moderate and severe crops separately into intra-only ffmpeg batches.
    use_tiled = tiled_codec and (lr_size[0] % 16 == 0) and (lr_size[1] % 16 == 0)
    for indices, severe in ((moderate_idx, False), (severe_idx, True)):
        for start in range(0, len(indices), max_codec_group):
            chunk = indices[start:start + max_codec_group]
            codec = str(rng.choice(["libx264", "libx265", "libsvtav1"], p=[.6, .3, .1]))
            pixel_format = "yuv420p10le" if rng.random() < .25 else "yuv420p"
            crf = int(rng.integers(30, 42) if severe else rng.integers(15, 29))
            if use_tiled:
                grid = 8 if len(chunk) >= 32 else 4
                decoded = codec_roundtrip_tiled(lr_buf[chunk], codec, pixel_format, crf, grid=grid)
            else:
                decoded = codec_roundtrip_batch(lr_buf[chunk], codec, pixel_format, crf)
            lr_buf[chunk] = decoded

    margin = 16
    hr_margin = margin * scale
    out_lr = np.empty((n, lr_size[1] - 2 * margin, lr_size[0] - 2 * margin, 3), dtype=np.uint8)
    out_hr = np.empty((n, h - 2 * hr_margin, w - 2 * hr_margin, 3), dtype=np.uint8)
    for i in range(n):
        lr_c = lr_buf[i, margin:-margin, margin:-margin]
        hr_c = hr_list[i][hr_margin:-hr_margin, hr_margin:-hr_margin]
        turns = int(rng.integers(4))
        flip = rng.random() < .5
        if turns:
            lr_c = np.rot90(lr_c, turns, axes=(0, 1))
            hr_c = np.rot90(hr_c, turns, axes=(0, 1))
        if flip:
            lr_c = lr_c[:, ::-1]
            hr_c = hr_c[:, ::-1]
        out_lr[i] = lr_c
        out_hr[i] = hr_c
    return out_lr, out_hr


def degrade(hr, scale, rng):
    n, h, w, _ = hr.shape
    size = (w // scale, h // scale)
    arm = int(rng.choice(4, p=[.15, .45, .30, .10]))
    kernel = rng.choice([Image.Resampling.BOX, Image.Resampling.BICUBIC,
                         Image.Resampling.LANCZOS])
    blur = rng.uniform(0, .8 if arm == 1 else 1.2) * scale if arm in (1, 2) else 0
    frames = []
    factor = rng.uniform(.65, 1)
    bits = int(rng.integers(5, 8)) if arm == 2 and rng.random() < .35 else 8
    for frame in hr:
        img = Image.fromarray(frame)
        if blur:
            img = img.filter(ImageFilter.GaussianBlur(blur))
        img = img.resize(size, kernel)
        if arm == 2:
            img = img.resize(tuple(round(x * factor) for x in size), Image.Resampling.BILINEAR)
            img = img.resize(size, Image.Resampling.BICUBIC)
        lr = np.asarray(img)
        if bits < 8:
            lr = lr >> (8 - bits) << (8 - bits)
        frames.append(lr)
    lr = np.stack(frames)
    if arm in (1, 2):
        lr = codec_roundtrip(lr, rng, arm == 2)
    return lr, arm


def load_rgb(path, high_bit_depth):
    if high_bit_depth:
        result = subprocess.run([
            "ffmpeg", "-v", "error", "-filter_threads", "1", "-i", str(path),
            "-vf", "zscale=d=error_diffusion,format=gbrp", "-frames:v", "1",
            "-threads", "1", "-c:v", "png", "-pix_fmt", "rgb24", "-f", "image2pipe", "-",
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if result.returncode:
            raise RuntimeError(f"{path}: {result.stderr.decode()}")
        with Image.open(BytesIO(result.stdout)) as source:
            return source.convert("RGB")
    with Image.open(path) as source:
        return source.convert("RGB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("private"))
    parser.add_argument("--manifest", type=Path, action="append",
                        help="Use explicit source manifests, such as a frozen evaluation set")
    parser.add_argument("--scales", type=int, nargs="+", choices=(2, 3, 4), default=[2, 3, 4])
    parser.add_argument("--patch", type=int, default=96)
    parser.add_argument("--full-frame", action="store_true",
                        help="Build one aligned video-size pair per manifest row")
    parser.add_argument("--per-source", type=int, default=8)
    parser.add_argument("--title", action="append")
    parser.add_argument("--source-qc", type=Path, help="Exclude suspect training IDs from this QC report")
    parser.add_argument("--splits", nargs="+", choices=("train", "val", "test"), default=["train", "val"])
    parser.add_argument("--limit", type=int,
                        help="cap selected rows (sorted by id) to bound pair generation")
    parser.add_argument("--shard", nargs=2, type=int, metavar=("INDEX", "COUNT"),
                        help="deterministic id-sorted shard for parallel runs")
    args = parser.parse_args()
    if args.patch < 64 or args.patch % 8:
        parser.error("--patch must be a multiple of eight, at least 64")
    root = args.root
    manifests = args.manifest or [root / name for name in (
        "manifest.jsonl", "pepper.jsonl", "morevna.jsonl", "sol-levante.jsonl", "illustrations.jsonl"
    ) if (root / name).exists()]
    rows = [json.loads(line) for path in manifests
            for line in path.read_text().splitlines()]
    splits = {}
    for row in rows:
        # Illustration splits are artist-disjoint by construction, so one title may
        # legitimately span splits; video titles must stay single-split.
        key = (row["title"], row["split"]) if row.get("origin") == "Danbooru" else row["title"]
        prior = splits.setdefault(key, row["split"])
        if prior != row["split"]:
            raise ValueError(f'Title crosses splits: {row["title"]}')
    rejected = set(json.loads(args.source_qc.read_text())["suspect"]) if args.source_qc else set()
    selected = []
    for row in rows:
        if row["split"] not in args.splits or (args.title and row["title"] not in args.title):
            continue
        if row["split"] != "train" or row["id"] not in rejected:
            selected.append(row)
    selected.sort(key=lambda row: str(row["id"]))
    if args.limit:
        selected = selected[:args.limit]
    if args.shard:
        index, count = args.shard
        selected = [row for i, row in enumerate(selected) if i % count == index]
    for row in selected:
        jobs = []
        for scale in args.scales:
            dataset = "pairs-full" if args.full_frame else f"pairs-v2-{args.patch}"
            folder = root / dataset / str(scale) / row["split"] / row["title"]
            for j in range(1 if args.full_frame else args.per_source):
                path = folder / f'{row["id"]}-{j:02}.npz'
                if not path.exists():
                    jobs.append((scale, path))
        if not jobs:
            continue
        images = [load_rgb(root / path, row.get("pix_fmt") == "rgb48be")
                  for path in row["files"]]
        w, h = images[0].size
        for scale, path in jobs:
            seed = int.from_bytes(hashlib.sha256(path.name.encode() + bytes([scale])).digest()[:8], "big")
            rng = np.random.default_rng(seed)
            if args.full_frame:
                # Chroma-subsampled codecs require even LR dimensions.
                x, y = 0, 0
                crop_w, crop_h = (v - v % (2 * scale) for v in (w, h))
                margin = 0
            else:
                crop_w = crop_h = scale * (args.patch + 32)
                if min(w, h) < crop_w:
                    continue
                x, y = int(rng.integers(w-crop_w+1)), int(rng.integers(h-crop_h+1))
                margin = 16
            hr = np.stack([np.asarray(img.crop((x, y, x+crop_w, y+crop_h))) for img in images])
            lr, arm = degrade(hr, scale, rng)
            if margin:
                border = margin * scale
                hr = hr[:, border:-border, border:-border]
                lr = lr[:, margin:-margin, margin:-margin]
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".tmp")
            with temp.open("wb") as stream:
                np.savez(stream, hr=hr, lr=lr, arm=arm, seed=np.uint64(seed),
                         xy=(x + margin * scale, y + margin * scale), context_xy=(x, y))
            temp.replace(path)



if __name__ == "__main__":
    main()
