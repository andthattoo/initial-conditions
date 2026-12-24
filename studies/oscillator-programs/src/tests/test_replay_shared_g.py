"""Synthetic CPU checks of the locked single-view Experiment 25 audit."""
import json
import unittest
from unittest.mock import patch

import numpy as np
import torch

from replay_shared_g import replay
import spatial_g


class SharedReplayTests(unittest.TestCase):
    def test_independent_decoder_matches_main_scores(self):
        rng = torch.Generator(device="cpu").manual_seed(25001)
        pixels = torch.randint(0, 256, (16, 28, 28), generator=rng, dtype=torch.uint8)
        labels = torch.arange(len(pixels)) % 10
        g = torch.randn(10, 96, generator=rng) * 0.024
        arch = "deskew_smooth_shift"
        u, v = [torch.from_numpy(a) for a in spatial_g.basis("sign", 96, arch)]
        blocks = (g[:, None, :] * u[None, :, :]) @ v.T
        x = spatial_g.prepare(pixels[:, None].float()/256, arch)
        expected = spatial_g.forward_fn(arch, "cpu")(x, blocks)
        result = replay(pixels, labels, g.numpy().astype("<f4").tobytes(), expected)
        self.assertEqual(result["correct"], int((expected.argmax(1) == labels).sum()))
        self.assertEqual(result["decision_changes"], 0)
        self.assertLess(result["max_diff"], 5e-5)
        self.assertEqual(sum(result["class_total"]), len(labels))
        json.dumps(result, allow_nan=False)

    def test_reference_arguments_and_confusion_orientation(self):
        pixels = torch.zeros(5, 28, 28, dtype=torch.uint8)
        labels = torch.tensor([0, 0, 2, 7, 9])
        payload = bytes(3840)
        scores = torch.eye(10)[[0, 2, 2, 0, 9]]
        expected = 2 * torch.eye(10)[[0, 0, 2, 0, 1]]
        with patch("predict_digit_g.predict", return_value=scores) as predict:
            result = replay(pixels, labels, payload, expected.numpy())
        predict.assert_called_once_with(pixels, payload, arch="deskew_smooth_shift",
                                        kind="sign", views=1, device="cpu")
        self.assertEqual(result["decision_changes"], 2)
        self.assertEqual(result["max_diff"], 2.0)
        self.assertEqual(result["correct"], 3)
        self.assertEqual(result["class_correct"], [1, 0, 1, 0, 0, 0, 0, 0, 0, 1])
        self.assertEqual(result["class_total"], [2, 0, 1, 0, 0, 0, 0, 1, 0, 1])
        confusion = np.zeros((10, 10), dtype=int)
        confusion[[0, 0, 2, 7, 9], [0, 2, 2, 0, 9]] = 1
        np.testing.assert_array_equal(result["confusion"], confusion)

    def test_reject_invalid_inputs_before_prediction(self):
        x = torch.zeros(2, 28, 28, dtype=torch.uint8)
        y = torch.tensor([0, 9])
        raw = bytes(3840)
        s = torch.zeros(2, 10)
        nonfinite = np.full((10, 96), np.inf, dtype="<f4").tobytes()
        with patch("predict_digit_g.predict") as predict:
            for args in [(x.float(), y, raw, s), (x[:, None], y, raw, s),
                         (x[:0], y[:0], raw, s[:0]), (x, y.float(), raw, s),
                         (x, y-1, raw, s), (x, y+1, raw, s), (x, y[:1], raw, s),
                         (x, y, raw[:-40], s), (x, y, raw + b"x", s),
                         (x, y, nonfinite, s), (x, y, raw, s.long()),
                         (x, y, raw, s[:1]), (x, y, raw, s + torch.nan)]:
                with self.assertRaises(ValueError):
                    replay(*args)
            predict.assert_not_called()

    def test_reject_nonfinite_replay(self):
        x = torch.zeros(2, 28, 28, dtype=torch.uint8)
        s = torch.zeros(2, 10)
        with patch("predict_digit_g.predict", return_value=s + torch.inf):
            with self.assertRaises(ValueError):
                replay(x, torch.tensor([0, 1]), bytes(3840), s)


if __name__ == "__main__":
    unittest.main()
