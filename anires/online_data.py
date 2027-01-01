"""Generate fresh aligned anime restoration pairs from curated HR sequences."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import multiprocessing as mp
import os
from pathlib import Path
import queue

import numpy as np
from PIL import Image
import torch

from .fast_decode import load_rgb_array
from .pairs import degrade, degrade_spatial_batch, load_rgb


def online_groups(rows, scale, crop, titles, max_pixels=36_000_000):
    groups = defaultdict(list)
    side = (crop + 32) * scale
    for row in rows:
        if row["split"] == "train" and (not titles or row["title"] in titles):
            w, h = row["width"], row["height"]
            if min(w, h) >= side and row["files"] and (not max_pixels or w * h <= max_pixels):
                groups[row["title"]].append(row)
    return dict(groups)


def sample_pair(row, root, scale, crop, rng, temporal):
    paths = row["files"]
    count = 2 if temporal else 1
    first = int(rng.integers(max(1, len(paths) - count + 1)))
    side = (crop + 32) * scale
    x = int(rng.integers(row["width"] - side + 1))
    y = int(rng.integers(row["height"] - side + 1))
    hr = np.stack([
        np.asarray(load_rgb(root / paths[min(first + i, len(paths) - 1)],
                            row.get("pix_fmt") == "rgb48be").crop((x, y, x + side, y + side)))
        for i in range(count)
    ])
    lr, _ = degrade(hr, scale, rng)
    margin = 16 * scale
    hr = hr[:, margin:-margin, margin:-margin]
    lr = lr[:, 16:-16, 16:-16]
    turns = int(rng.integers(4))
    flip = rng.random() < .5
    pair = [np.rot90(array, turns, axes=(1, 2)) for array in (lr, hr)]
    return tuple(array[:, :, ::-1] if flip else array for array in pair)


def online_batches(groups, root, scale, crop, batch, seed, workers, temporal, steps):
    titles = list(groups)
    primary = [title for title in titles if title != "pepper-carrot"] or titles

    def load(sequence, index):
        rng = np.random.default_rng((seed, *sequence, index))
        title = "pepper-carrot" if "pepper-carrot" in groups and rng.random() < .2 else rng.choice(primary)
        rows = groups[title]
        return sample_pair(rows[int(rng.integers(len(rows)))], root, scale, crop, rng, temporal)

    def submit(pool, sequence):
        return [pool.submit(load, sequence, index) for index in range(batch)] if sequence is not None else []

    # Keep one batch ahead of the trainer, with seeds independent of worker completion order.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        steps = iter(steps)
        pending = submit(pool, next(steps, None))
        while pending:
            pairs = [job.result() for job in pending]
            pending = submit(pool, next(steps, None))
            yield tuple(torch.from_numpy(np.concatenate(arrays)).permute(0, 3, 1, 2)
                        for arrays in zip(*pairs))


def _fast_worker(worker_id, compact_groups, root_str, scale, crop, batch,
                 seed, start_step, crops_per_image, out_queue, stop_event,
                 tiled_codec=False, fast_decode=False, super_batch=0, prod_degrade=False):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    Image.MAX_IMAGE_PIXELS = None
    root = Path(root_str)
    titles = list(compact_groups)
    has_pepper = "pepper-carrot" in compact_groups
    primary = [t for t in titles if t != "pepper-carrot"] or titles
    rng = np.random.default_rng((seed, start_step, worker_id))
    side = (crop + 32) * scale
    chunk_size = max(batch, super_batch) if super_batch else batch
    chunk_size = ((chunk_size + batch - 1) // batch) * batch
    # Hold at least 2x chunk crops in a local shuffle buffer so batches mix distinct images.
    target_pool = max(chunk_size * 2, crops_per_image * 8)
    pool = []

    def refill_once():
        title = "pepper-carrot" if has_pepper and rng.random() < .2 else primary[int(rng.integers(len(primary)))]
        entries = compact_groups[title]
        files, w, h, high_bd = entries[int(rng.integers(len(entries)))]
        rel = files[int(rng.integers(len(files)))]
        try:
            if fast_decode:
                arr = load_rgb_array(root / rel, high_bd)
                ih, iw = arr.shape[:2]
            else:
                img = load_rgb(root / rel, high_bd)
                iw, ih = img.size
                arr = np.asarray(img)
        except Exception:
            return
        if iw < side or ih < side:
            return
        max_x = iw - side
        max_y = ih - side
        # Extract multiple distinct crops per decode to amortize PNG/JPEG decoding cost.
        k = crops_per_image if (max_x > 0 or max_y > 0) else 1
        for _ in range(k):
            x = int(rng.integers(max_x + 1))
            y = int(rng.integers(max_y + 1))
            pool.append(arr[y:y + side, x:x + side].copy())

    while not stop_event.is_set():
        while len(pool) < target_pool and not stop_event.is_set():
            refill_once()
        if stop_event.is_set() or len(pool) < chunk_size:
            break
        # Sample chunk without replacement from shuffled positions across the pool.
        idxs = rng.choice(len(pool), size=chunk_size, replace=False)
        idx_set = set(idxs.tolist())
        hr_batch = [pool[i] for i in idxs]
        pool = [item for i, item in enumerate(pool) if i not in idx_set]
        try:
            lr_all, hr_all = degrade_spatial_batch(hr_batch, scale, rng, tiled_codec=tiled_codec, prod_degrade=prod_degrade)
        except Exception:
            continue
        # Output contiguous NHWC uint8 batch slices; GPU converts to channels_last efficiently.
        for offset in range(0, chunk_size, batch):
            lr_np = np.ascontiguousarray(lr_all[offset:offset + batch])
            hr_np = np.ascontiguousarray(hr_all[offset:offset + batch])
            while not stop_event.is_set():
                try:
                    out_queue.put((lr_np, hr_np), timeout=0.2)
                    break
                except queue.Full:
                    continue


def fast_online_batches(groups, root, scale, crop, batch, seed, workers,
                        crops_per_image=4, prefetch=8, start_step=0,
                        tiled_codec=False, fast_decode=False, super_batch=0, prod_degrade=False):
    """High-throughput multiprocess online loader with multi-crop decode amortization
    and intra-only batched ffmpeg codec degradation.
    """
    if workers < 1:
        raise ValueError("workers must be positive")
    if crops_per_image < 1:
        raise ValueError("crops_per_image must be positive")
    # Strip manifest rows to minimal tuples so spawn pickling is near-instant.
    compact_groups = {
        title: [(tuple(r["files"]), int(r["width"]), int(r["height"]),
                 r.get("pix_fmt") == "rgb48be") for r in rows]
        for title, rows in groups.items()
    }
    ctx = mp.get_context("spawn")
    out_queue = ctx.Queue(maxsize=prefetch)
    stop_event = ctx.Event()
    procs = [
        ctx.Process(
            target=_fast_worker,
            args=(wid, compact_groups, str(root), scale, crop, batch,
                  seed, start_step, crops_per_image, out_queue, stop_event,
                  tiled_codec, fast_decode, super_batch, prod_degrade),
            daemon=True,
        )
        for wid in range(workers)
    ]
    for p in procs:
        p.start()
    try:
        while True:
            try:
                lr_np, hr_np = out_queue.get(timeout=0.5)
            except queue.Empty:
                if not any(p.is_alive() for p in procs):
                    raise RuntimeError("All online data workers exited unexpectedly")
                continue
            lr_t = torch.from_numpy(lr_np).permute(0, 3, 1, 2)
            hr_t = torch.from_numpy(hr_np).permute(0, 3, 1, 2)
            if torch.cuda.is_available():
                lr_t = lr_t.pin_memory()
                hr_t = hr_t.pin_memory()
            yield lr_t, hr_t
    finally:
        stop_event.set()
        while True:
            try:
                out_queue.get_nowait()
            except Exception:
                break
        for p in procs:
            p.join(timeout=2.0)
            if p.is_alive():
                p.terminate()
                p.join(timeout=1.0)
        out_queue.close()
