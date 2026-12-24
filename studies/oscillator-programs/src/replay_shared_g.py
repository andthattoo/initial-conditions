"""Replay Experiment 25 through the standalone, single-view digit decoder."""
import numpy as np
import torch

import predict_digit_g


@torch.no_grad()
def replay(pixels, labels, raw_g, expected, device="cpu"):
    """Audit the independent replay against labels and main-path scores.

    Confusion rows are true classes and columns are replayed predictions.
    Rows and per-class counts are always present in numeric order 0 through 9.
    """
    if (not torch.is_tensor(pixels) or pixels.dtype != torch.uint8
            or pixels.ndim != 3 or pixels.shape[1:] != (28, 28) or not len(pixels)):
        raise ValueError("Expected nonempty uint8 pixels of shape (N,28,28)")
    n = len(pixels)
    if (not torch.is_tensor(labels) or labels.dtype != torch.long
            or labels.shape != (n,) or ((labels < 0) | (labels >= 10)).any()):
        raise ValueError("Expected N long labels in [0,9]")
    if not isinstance(raw_g, bytes) or len(raw_g) != 10 * 96 * 4:
        raise ValueError("Expected exactly 960 little-endian FP32 gains")
    if not np.isfinite(np.frombuffer(raw_g, dtype="<f4")).all():
        raise ValueError("Nonfinite gains")
    if isinstance(expected, np.ndarray):
        expected = torch.as_tensor(expected)
    if (not torch.is_tensor(expected) or not expected.is_floating_point()
            or expected.shape != (n, 10) or not torch.isfinite(expected).all()):
        raise ValueError("Expected finite floating point scores of shape (N,10)")

    scores = predict_digit_g.predict(pixels, raw_g, arch="deskew_smooth_shift",
                                     kind="sign", views=1, device=device)
    if (scores.shape != (n, 10) or not scores.is_floating_point()
            or not torch.isfinite(scores).all()):
        raise ValueError("Invalid replay scores")
    scores = scores.to(device="cpu", dtype=torch.float64)
    expected = expected.to(device="cpu", dtype=torch.float64)
    predictions = scores.argmax(1)
    counts = torch.bincount(10 * labels.cpu() + predictions, minlength=100).reshape(10, 10)
    return dict(correct=int(counts.trace()),
                decision_changes=int((predictions != expected.argmax(1)).sum()),
                max_diff=float((scores - expected).abs().max()),
                confusion=counts.tolist(),
                class_correct=counts.diagonal().tolist(),
                class_total=counts.sum(1).tolist())
