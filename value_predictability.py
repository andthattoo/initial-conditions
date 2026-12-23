"""Can shared functions predict value vectors for symbols absent from fitting?

This diagnostic concerns interpolation of the fixed Q5 table. Its upstream
prototypes were centered and quantized jointly before these splits.
"""
import numpy as np

from phase_rules import PhaseRule


def _features(alphabet, seed):
    t = np.arange(len(alphabet))
    index = t / 191
    numeric = alphabet.astype(float) / 15000
    value, cue = PhaseRule("poly31").banks(32)
    phases = np.column_stack((value[t], cue[t]))

    def fourier(indices, pairs):
        angle = (2*np.pi / len(t)) * indices[:, None] * np.arange(1, pairs+1)
        return np.column_stack((np.cos(angle), np.sin(angle)))

    return {
        "index_quadratic": np.column_stack((index, index**2)),
        "index_cubic": np.column_stack((index, index**2, index**3)),
        "token_id_cubic": np.column_stack((numeric, numeric**2, numeric**3)),
        "fourier_8": fourier(t, 8),
        "fourier_32": fourier(t, 32),
        "poly31": np.column_stack((phases.real, phases.imag)).astype(float),
        "permuted_fourier_8": fourier(np.random.default_rng(seed+1).permutation(t), 8),
    }


def _fit_fold(features, table, test):
    """Train-only ridge with per-head generalized cross-validation (GCV).

    The SVD diagonalizes the smoother. Shrinkage d for a left singular
    direction u removes d*(2-d)*||u.T@y||² from residual sum of squares.
    The effective parameter count includes the unpenalized intercept.
    """
    train = np.ones(len(table), dtype=bool)
    train[test] = False
    y = table[train]
    n, heads, width = y.shape
    mean = y.mean(0)
    xc = features - features[train].mean(0)
    std = xc[train].std(0)
    x = xc / np.where(std > 1e-10, std, 1.)
    u, s, vt = np.linalg.svd(x[train], full_matrices=False)
    centered = y - mean
    projection = (u.T @ centered.reshape(n, -1)).reshape(len(s), heads, width)
    penalty = n * np.array([1e-6, 1e-4, .01, .1, 1., 10., 100., np.inf])
    inv = s / (s*s + penalty[:, None])
    d = inv * s
    rss = (centered**2).sum((0,2)) - (d*(2-d)) @ (projection**2).sum(2)
    gcv = np.maximum(0., rss) / (n - 1 - d.sum(1, keepdims=True))**2
    coeff = projection * inv[gcv.argmin(0)].T[:, :, None]
    fit = (x[test] @ vt.T) @ coeff.reshape(len(s), -1)
    return mean + fit.reshape(len(test), heads, width), mean


def diagnostic(table, alphabet, seed=5107):
    """Pool out-of-fold squared errors before taking per-head R² and their mean."""
    table = np.asarray(table, dtype=np.float64)
    alphabet = np.asarray(alphabet)
    if table.shape != (192,4,128) or not np.isfinite(table).all():
        raise ValueError("Expected finite 192 x 4 x 128 value vectors")
    if (alphabet.shape != (192,) or alphabet.dtype.kind not in "iu"
            or not np.all(alphabet[1:] > alphabet[:-1])):
        raise ValueError("Expected 192 strictly increasing integer token IDs")
    folds = np.split(np.random.default_rng(seed).permutation(len(table)), 6)
    methods = {}
    for name, x in _features(alphabet, seed).items():
        err, base = np.zeros(4), np.zeros(4)
        for test in folds:
            fit, mean = _fit_fold(x, table, test)
            err += ((table[test]-fit)**2).sum((0,2))
            base += ((table[test]-mean)**2).sum((0,2))
        r2 = [float(1-a/b) if b else None for a,b in zip(err,base)]
        valid = [r for r in r2 if r is not None]
        methods[name] = dict(features=x.shape[1], r2=r2,
                             mean_r2=float(np.mean(valid)) if valid else None)
    return dict(seed=int(seed), folds=len(folds), held_out_per_fold=len(folds[0]),
                baseline="Training mean per coordinate in each fold",
                fit="Ridge per head, training-only GCV including the mean-only limit",
                methods=methods)
