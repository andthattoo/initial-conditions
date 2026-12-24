"""Check program isolation, exact first derivatives, and causal image streaming."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import phase_lattice as phase
from stream_phase import continuous
from train_phase import operator_probes
from spatial_g import forward_fn


class StreamTests(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(27014)
        self.state = .02*torch.randn((5, 2, 96), generator=gen, dtype=torch.float64)
        self.pixels = torch.randint(0, 256, (9, 28, 28), generator=gen, dtype=torch.uint8)

    def test_program_can_be_deleted_after_initialization(self):
        with tempfile.TemporaryDirectory() as d:
            raw = Path(d)/"program.state"
            raw.write_bytes(self.state.numpy().astype("<f4").tobytes())
            z = phase.initial_state(raw.read_bytes())
            model = phase.Machine(z)
            raw.unlink()
        z.zero_()
        expected, _ = phase.score(self.pixels, self.state.float().double())
        torch.testing.assert_close(model.read(self.pixels), expected, atol=1e-10, rtol=1e-10)

    def test_order_and_frame_parity(self):
        output, end = continuous(self.pixels, self.state)
        parallel, _ = phase.score(self.pixels, self.state)
        torch.testing.assert_close(output, parallel, atol=2e-10, rtol=2e-10)
        torch.testing.assert_close(end, -self.state, atol=1e-12, rtol=0.)
        reverse, end2 = continuous(self.pixels.flip(0), self.state)
        torch.testing.assert_close(reverse.flip(0), output, atol=2e-10, rtol=2e-10)
        torch.testing.assert_close(end, end2, rtol=0., atol=0.)

    def test_probed_training_path_matches_direct_field_and_gradient(self):
        # The training optimization computes the action on unit inputs once per batch.
        for n in (4, 5):
            z = self.state[:n].clone().requires_grad_()
            fixed = phase.fixed_law(z)
            images = phase.center(self.pixels[:2, None].double()/256.)
            direct, _ = phase.field(images, z, fixed)
            # Torch reference uses a float32 pooling summary. Compare full derivatives in FP32.
            z2 = z.detach().float().requires_grad_()
            fast = forward_fn("deskew_smooth_shift", "cpu")(images.float(),
                       operator_probes(z2, phase.fixed_law(z2)))
            torch.testing.assert_close(direct.float(), fast, atol=3e-4, rtol=1e-4)
            ga = torch.autograd.grad(direct.square().mean(), z)[0]
            gb = torch.autograd.grad(fast.square().mean(), z2)[0]
            self.assertLess(float((ga-gb.double()).norm()/ga.norm()), 1e-3)
            self.assertEqual(torch.count_nonzero(gb).item(), n*192)

    def test_mixer_matches_multiplication_with_balanced_inputs(self):
        x = torch.linspace(-10, 10, 3*96, dtype=torch.float32).reshape(3, 96)
        expected = x.double()*self.state[:, 0].sum(0)
        real = phase.mixer(x, self.state.float())
        torch.testing.assert_close(real.double(), expected, atol=5e-7, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
