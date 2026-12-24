"""Synthetic CPU equivalence checks for the half-integer oscillator program."""
import unittest

import numpy as np
import torch

from compile_phase import compile_state
from phase_lattice import Machine, advance, initial_state, mixer, score
import spatial_g


_ARCH = "deskew_smooth_shift"


def _phase(times):
    """Complex exponential oracle independent of the real two-site update."""
    frequencies = np.arange(1, 10, 2) * np.pi / 10
    return np.exp(1j * np.outer(times, frequencies))


def _gains(state):
    z = state[:, 0].astype(np.float64) + 1j * state[:, 1].astype(np.float64)
    return (_phase(np.arange(10)) @ z).real


def _images():
    rng = torch.Generator(device="cpu").manual_seed(27001)
    x = torch.randint(0, 256, (6, 28, 28), generator=rng, dtype=torch.uint8)
    x[0].zero_()
    x[1].zero_()
    x[1, 4:19, 7:10] = 192
    x[1, 17:20, 7:22] = 255
    return x


@torch.no_grad()
def _reference(pixels, g):
    # Original fixed-sign implementation with ordinary convolutional kernels.
    u, v = [torch.from_numpy(a) for a in spatial_g.basis("sign", 96, _ARCH)]
    weights = (torch.tensor(g, dtype=torch.float32)[:, None] * u) @ v.T
    images = spatial_g.prepare(pixels[:, None].float()/256, _ARCH)
    return spatial_g.forward_fn(_ARCH, "cpu")(images, weights)


class PhaseEquivalenceTests(unittest.TestCase):
    def test_compiler_spans_all_ten_rows_without_growing_storage(self):
        rng = np.random.default_rng(27002)
        g = rng.normal(0, 0.025, size=(10, 96)).astype(np.float32)
        g[:, :10] = np.eye(10)
        g[:, 10] = 0
        original = g.copy()
        state = compile_state(g)
        self.assertIsInstance(state, np.ndarray)
        self.assertEqual(state.shape, (5, 2, 96))
        self.assertEqual(state.dtype, np.float32)
        self.assertEqual(state.nbytes, 3840)
        np.testing.assert_array_equal(g, original)
        np.testing.assert_allclose(_gains(state), g, atol=4e-8, rtol=2e-6)
        # Over ten sites the real sine and cosine columns have squared norm 5.
        np.testing.assert_allclose(5 * np.sum(state.astype(float)**2, axis=(0, 1)),
                                   np.sum(g.astype(float)**2, axis=0), rtol=3e-7)

    def test_rotation_direction_energy_and_antiperiod(self):
        rng = np.random.default_rng(27003)
        original = torch.from_numpy(rng.standard_normal((5, 2, 96)))
        initial = original[:, 0].numpy() + 1j * original[:, 1].numpy()
        rotations = _phase(np.arange(21))
        state = original.clone()
        energy = original.square().sum(1)
        for t in range(1, 21):
            previous = state.clone()
            next_state = advance(state)
            torch.testing.assert_close(state, previous, rtol=0, atol=0)
            state = next_state
            expected = rotations[t, :, None] * initial
            target = torch.from_numpy(np.stack((expected.real, expected.imag), axis=1))
            torch.testing.assert_close(state, target, atol=5e-14, rtol=5e-14)
            torch.testing.assert_close(state.square().sum(1), energy, atol=2e-13, rtol=2e-14)
            if t in (10, 20):
                torch.testing.assert_close(state, -original if t == 10 else original,
                                           atol=5e-14, rtol=5e-14)

    def test_square_law_product_at_arbitrary_phase(self):
        rng = np.random.default_rng(27004)
        state = torch.from_numpy(rng.normal(0, .012, (5, 2, 96)))
        for shape in [(96,), (3, 96), (2, 5, 4, 96)]:
            x = torch.from_numpy(rng.standard_normal(shape))
            x[..., :3] = torch.tensor([-128., 0., 128.])
            before_x, before_state = x.clone(), state.clone()
            expected = x * state[:, 0].sum(0)
            actual = mixer(x, state)
            torch.testing.assert_close(actual, expected, rtol=2e-13, atol=2e-13)
            torch.testing.assert_close(x, before_x, rtol=0, atol=0)
            torch.testing.assert_close(state, before_state, rtol=0, atol=0)
            state = advance(state)

    def _check_score(self, state, gains):
        pixels = _images()
        saved = pixels.clone(), state.clone()
        expected = _reference(pixels, gains)
        result, final = score(pixels, state)
        self.assertEqual(result.shape, (len(pixels), 10))
        self.assertTrue(torch.isfinite(result).all())
        self.assertGreater(float(expected.abs().max()), 0)
        # The earlier spatial implementation evaluates the full graph in FP32.
        torch.testing.assert_close(result.double(), expected.double(), atol=5e-5, rtol=2e-5)
        torch.testing.assert_close(result.argmax(1), expected.argmax(1))
        torch.testing.assert_close(final, -saved[1], atol=2e-14, rtol=2e-14)
        torch.testing.assert_close(pixels, saved[0], atol=0, rtol=0)
        torch.testing.assert_close(state, saved[1], atol=0, rtol=0)

    def test_compiled_program_scores_match_prior_spatial_path(self):
        rng = np.random.default_rng(27005)
        gains = rng.normal(0, .025, (10, 96)).astype(np.float32)
        self._check_score(torch.from_numpy(compile_state(gains)).double(), gains)

    def test_uncompiled_continuous_state_matches_closed_form_gains(self):
        # No compiler used here. Every arbitrary initial condition should
        # realize the ten gain rows given by the sampled complex exponential.
        rng = np.random.default_rng(27006)
        raw = rng.normal(0, .011, (5, 2, 96))
        self._check_score(torch.from_numpy(raw.copy()), _gains(raw))

    def test_machine_sign_clock_across_unequal_batches(self):
        rng = np.random.default_rng(27007)
        raw = rng.normal(0, .011, (5, 2, 96)).astype("<f4")
        start = initial_state(raw.tobytes())
        machine = Machine(start)
        pixels = _images()
        expected, _ = score(pixels, start)
        scores = []
        for i, batch in enumerate((pixels[:1], pixels[1:4], pixels[4:]), 1):
            scores.append(machine.read(batch))
            self.assertEqual(machine.polarity, (-1)**i)
            torch.testing.assert_close(machine.state, (-1)**i * start,
                                       atol=2e-14, rtol=2e-14)
        torch.testing.assert_close(torch.cat(scores), expected, atol=1e-11, rtol=1e-11)
        torch.testing.assert_close(start, torch.from_numpy(raw).double(), atol=0, rtol=0)

    def test_four_pairs_drop_last_band_and_frozen_repeats_first_row(self):
        raw = np.random.default_rng(27008).normal(0, .011, (4, 2, 96)).astype("<f4")
        state = initial_state(raw.tobytes(), pairs=4)
        padded = np.pad(raw, ((0, 1), (0, 0), (0, 0)))
        gains = _gains(padded)
        self._check_score(state, gains)
        pixels = _images()
        frozen, end = score(pixels, state, frozen=True)
        expected = _reference(pixels, np.repeat(gains[:1], 10, axis=0))
        torch.testing.assert_close(frozen.double(), expected.double(), atol=5e-5, rtol=2e-5)
        torch.testing.assert_close(end, state, atol=0, rtol=0)

    def test_reject_invalid_gain_and_state_payloads(self):
        for g in [np.zeros((96, 10)), np.full((10, 96), np.nan)]:
            with self.assertRaises(ValueError):
                compile_state(g)
        for payload in [bytes(3839), np.full((5, 2, 96), np.inf, dtype="<f4").tobytes()]:
            with self.assertRaises(ValueError):
                initial_state(payload)


if __name__ == "__main__":
    unittest.main()
