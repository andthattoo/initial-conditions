"""Full Fourier recoding control for Experiment 05. Keeps all 192 modes."""
import os
if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from value_laws import HEADS, N, WIDTH, basis

MAGIC = b"LBX1"


class ExactSpectrum:
    """Reconstruct requested rows in FP64, then round the outputs to FP32.

    The round trip is checked on the actual Q5 values. Arbitrary tables
    with exact zeros or tiny entries need not round trip bit for bit.
    """
    shape = (N, HEADS, WIDTH)

    def __init__(self, payload):
        size = len(MAGIC) + 8*N*HEADS*WIDTH
        if (payload.dtype != np.uint8 or payload.shape != (size,)
                or payload[:len(MAGIC)].tobytes() != MAGIC):
            raise ValueError("Invalid full Fourier payload")
        self.packed = payload
        self.packed.flags.writeable = False
        self.coeff = np.frombuffer(payload, "<f8", offset=len(MAGIC)).reshape(self.shape)
        if not np.isfinite(self.coeff).all():
            raise ValueError("Nonfinite Fourier coefficient")

    @classmethod
    def fit(cls, table):
        x = np.asarray(table, dtype=np.float64)
        if x.shape != cls.shape or not np.isfinite(x).all():
            raise ValueError("Expected finite 192 x 4 x 128 table")
        phi = basis(np.arange(N), "full", 95)
        c = phi.T @ x.reshape(N, -1)
        return cls(np.frombuffer(MAGIC + c.astype("<f8").tobytes(), dtype=np.uint8))

    @property
    def nbytes(self):
        return self.packed.nbytes

    def __getitem__(self, rows):
        idx = np.asarray(np.arange(N)[rows])
        phi = basis(idx, "full", 95)
        y = phi @ self.coeff.reshape(N, -1)
        return y.reshape(*idx.shape, HEADS, WIDTH).astype(np.float32)


def main(args):
    from check_env import model, snapshot
    from compress_values import compare, dump
    from experiment_values import prepare
    from phase_memory import Memory, apply_readout
    from trace_heads import NAMES, forward

    plan = json.loads((args.source/"plan.json").read_text())
    path = snapshot(args.model)
    if path.name != plan["revision"] or NAMES != plan["heads"]:
        raise ValueError("Unexpected checkpoint or heads")
    basefile = args.source/"poly31.npz"
    base = Memory.load(basefile)
    values = base.table[:]
    args.output.mkdir(parents=True, exist_ok=True)
    file = args.output/"exact_fourier.npz"
    replace(base, table=ExactSpectrum.fit(values)).save(file)
    m = Memory.load(file)
    full_equal = m.table[:].tobytes() == values.tobytes()
    single_equal = all(m.table[i].tobytes() == values[i].tobytes() for i in range(N))
    if not (full_equal and single_equal):
        raise RuntimeError("Fourier reconstruction changed FP32 values")

    d = dict(np.load(args.examples, allow_pickle=False))
    ix = np.flatnonzero(d["split"]=="test")
    if not np.array_equal(d["alphabet"], base.alphabet):
        raise ValueError("Unexpected token alphabet")
    x, tokens, w, read = prepare(base, d, ix, args.workers)
    patch = apply_readout(x, read, m.table, m.gains, m.bias)
    if patch.tobytes() != w.tobytes():
        raise RuntimeError("Fourier reconstruction changed final head writes")
    ref = dict(np.load(args.run/"test"/"stored_pred.npz", allow_pickle=False))
    pred = forward(model(path), d, ix, 32, patch=patch)
    np.savez(args.run/"test"/"exact_fourier_pred.npz", **pred)
    groups = len(ix)//4
    draws = np.random.default_rng(5111).integers(groups, size=(5000,groups))
    report = compare(ref, pred, d, ix, draws)
    report.update(family="full", features=N, coefficient_count=values.size,
                  coefficient_dtype="float64", table_bytes=m.table.nbytes,
                  model_bytes=file.stat().st_size, stored_table_bytes=base.table.nbytes,
                  stored_model_bytes=basefile.stat().st_size, split="test", groups=groups,
                  standalone=int((tokens==d["target"][ix]).sum()),
                  values_bitwise=full_equal, single_rows_bitwise=single_equal,
                  writes_bitwise=True, top_equal=bool(np.array_equal(ref["top"],pred["top"])),
                  logp_equal=bool(np.array_equal(ref["logp"],pred["logp"])),
                  description="Invertible change of basis at full rank. No dimensional reduction.")
    dump(file.with_suffix(".json"), report)
    print("Exact Fourier", report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("results/qwen3_04"))
    p.add_argument("--examples", type=Path, default=Path("runs/qwen3_02/examples.npz"))
    p.add_argument("--run", type=Path, default=Path("runs/qwen3_05"))
    p.add_argument("--output", type=Path, default=Path("results/qwen3_05"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--model", type=Path)
    main(p.parse_args())
