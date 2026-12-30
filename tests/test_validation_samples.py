"""Regression test ensuring validation_samples skips solid-color patches."""
import numpy as np

from anires.train import validation_samples


def test_validation_samples_skips_flat_white_patches(tmp_path):
    scale = 2
    border = 17 * scale
    group = tmp_path / str(scale) / "val" / "synth"
    group.mkdir(parents=True)
    rng = np.random.default_rng(0)

    for i in range(6):
        lr = np.full((1, 96, 96, 3), 255, dtype=np.uint8)
        hr = np.full((1, 192, 192, 3), 255, dtype=np.uint8)
        np.savez(group / f"flat_{i}.npz", lr=lr, hr=hr)

    for i in range(6):
        lr = rng.integers(0, 256, size=(1, 96, 96, 3), dtype=np.uint8)
        hr = rng.integers(0, 256, size=(1, 192, 192, 3), dtype=np.uint8)
        np.savez(group / f"tex_{i}.npz", lr=lr, hr=hr)

    samples = validation_samples(tmp_path, scale=scale)
    assert len(samples) == 6
    for title, _, hr_t in samples:
        assert title == "synth"
        inner = hr_t[..., border:-border, border:-border]
        assert float(inner.std()) >= 1e-3
