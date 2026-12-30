import copy
import unittest

import torch

from anires.evaluate import tiled
from anires.model import AniRes


class FoldingTest(unittest.TestCase):
    def test_native_shapes_and_border_parity(self):
        torch.manual_seed(86)
        torch.set_num_threads(2)
        for gate in ("tanh", "linear", "none"):
            model = AniRes(gate=gate, scales=(2, 3, 4)).eval()
            with torch.no_grad():
                for head in model.heads.values():
                    head.residual.weight.normal_(std=.02)
                for block in model.body:
                    block.body[-1].dense.weight.add_(
                        0.01 * torch.randn_like(block.body[-1].dense.weight))
                    if block.gate is not None:
                        block.gate.weight.normal_(std=0.02)
            reference = copy.deepcopy(model).double()
            folded = model.folded()
            folded_double = reference.folded()
            with torch.inference_mode():
                for h, w in [(1, 1), (2, 3), (17, 25), (64, 96)]:
                    impulse = torch.zeros(1, 3, h, w)
                    impulse[:, :, 0, -1] = 1
                    for rgb in (torch.rand_like(impulse), impulse):
                        for scale in (2, 3, 4):
                            output = folded(rgb, scale)
                            self.assertEqual(output.shape, (1, 3, scale*h, scale*w))
                            torch.testing.assert_close(output, model(rgb, scale),
                                                       atol=2e-6, rtol=2e-6)
                            torch.testing.assert_close(
                                folded_double(rgb.double(), scale),
                                reference(rgb.double(), scale), atol=1e-12, rtol=1e-12)

    def test_tiling_preserves_internal_boundaries(self):
        torch.manual_seed(86)
        torch.set_num_threads(2)
        folded = AniRes(scales=(2, 3)).folded()
        with torch.no_grad():
            for head in folded.heads.values():
                head.residual.weight.normal_(std=.03)
            image = torch.rand(1, 3, 83, 91)
            halo = 17
            padded = torch.nn.functional.pad(image, (halo,) * 4, mode="reflect")
            for scale in (2, 3):
                result = tiled(image, lambda patch: folded(patch, scale), scale, halo, tile=37)
                border = halo * scale
                reference = folded(padded, scale)[:, :, border:-border, border:-border]
                torch.testing.assert_close(result, reference, atol=2e-6, rtol=2e-6)
