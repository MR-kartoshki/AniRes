"""Tests for intra-only batched codec roundtrip and fast multiprocess online loader."""
from contextlib import closing

import numpy as np
from PIL import Image

from anires.online_data import fast_online_batches, online_groups
from anires.pairs import codec_roundtrip_batch, degrade_spatial_batch


def test_codec_roundtrip_batch_intra_only_all_codecs():
    rng = np.random.default_rng(123)
    frames = rng.integers(0, 256, (6, 112, 112, 3), dtype=np.uint8)
    for codec in ("libx264", "libx265", "libsvtav1"):
        for pix_fmt in ("yuv420p", "yuv420p10le"):
            out = codec_roundtrip_batch(frames, codec, pix_fmt, crf=24)
            assert out.shape == frames.shape
            assert out.dtype == np.uint8
            # Verify no frame collapsed to constant or bled identically into neighbors.
            assert float(out.std()) > 20.0
            assert not np.array_equal(out[0], out[1])


def test_degrade_spatial_batch_shapes_alignment_and_diversity():
    rng = np.random.default_rng(7)
    side = (80 + 32) * 2
    hr_list = [rng.integers(0, 256, (side, side, 3), dtype=np.uint8) for _ in range(16)]
    lr, hr = degrade_spatial_batch(hr_list, scale=2, rng=rng)
    assert lr.shape == (16, 80, 80, 3)
    assert hr.shape == (16, 160, 160, 3)
    assert lr.dtype == np.uint8 and hr.dtype == np.uint8
    assert not np.array_equal(hr[0], hr[1])
    # Downsampled HR should correlate closely with degraded LR.
    for i in range(16):
        down = np.asarray(Image.fromarray(hr[i]).resize((80, 80), Image.Resampling.BOX), dtype=np.float32)
        mae = np.abs(down - lr[i].astype(np.float32)).mean()
        assert mae < 40.0, f"crop {i} alignment MAE too high: {mae}"


def test_fast_online_batches_yields_and_shuts_down(tmp_path):
    rng = np.random.default_rng(99)
    rows = []
    for i in range(4):
        p = tmp_path / f"img_{i}.png"
        arr = rng.integers(0, 256, (300, 300, 3), dtype=np.uint8)
        Image.fromarray(arr).save(p)
        rows.append({
            "title": "test-anime",
            "split": "train",
            "width": 300,
            "height": 300,
            "files": [p.name],
        })
    groups = online_groups(rows, scale=2, crop=80, titles=None)
    assert len(groups["test-anime"]) == 4
    with closing(fast_online_batches(groups, tmp_path, scale=2, crop=80, batch=4,
                                     seed=42, workers=2, crops_per_image=2, prefetch=2)) as gen:
        lr, hr = next(gen)
        assert lr.shape == (4, 3, 80, 80)
        assert hr.shape == (4, 3, 160, 160)
        assert lr.dtype.is_floating_point is False
        assert hr.dtype.is_floating_point is False
        lr2, hr2 = next(gen)
        assert lr2.shape == (4, 3, 80, 80)
        assert not np.array_equal(hr.numpy(), hr2.numpy())
