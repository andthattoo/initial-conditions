"""Identify B ReLU(Ax) from observations. No teacher implementation or weights."""
import argparse
from fractions import Fraction
import json
from math import lcm
from pathlib import Path

import numpy as np

from exact_relu_ring import ExactProgram
from linear_lattice import Program, compile_map, tick

SCAN_SEED = 16002
MODES = ("exact", "float64", "float32")


def _scan(observe, width, mode, seed, max_depth, retries):
    """Two connected chords span a half-turn. Refine only bent intervals.

    Endpoints have integer coordinates and all midpoints are dyadic.
    Exact responses stay rational throughout the identification procedure.
    """
    if mode not in MODES or width < 1 or not 0 <= max_depth <= 24 or retries < 1:
        raise ValueError("Invalid observation protocol")
    exact = mode == "exact"
    eps = 0 if exact else np.finfo(mode).eps
    rng = np.random.default_rng(seed)
    trials = []
    for attempt in range(retries):
        u, v = rng.integers(-64, 65, size=(2, width)).astype(np.float64)
        points = [u, v, -u]
        a, b, c = [observe(x) for x in points]
        current = [(0, 0, u, v, a, b), (1, 0, v, -u, b, c)]
        history, counts = [], []
        trials.append(counts)
        for level in range(max_depth + 1):
            live, following = [], []
            for side, index, left, right, yl, yr in current:
                mid = (left + right) * .5
                ym = observe(mid)
                gap = yl + yr - 2 * ym
                size = max(abs(gap))
                if exact:
                    keep = size != 0
                else:
                    scale = max(max(abs(yl)), max(abs(yr)), max(abs(ym)))
                    keep = size > 32 * eps * scale
                if not keep:
                    continue
                live.append((side, index, level, gap))
                following.extend([(side, 2 * index, left, mid, yl, ym),
                                  (side, 2 * index + 1, mid, right, ym, yr)])
            history.extend(live)
            counts.append(len(live))
            if len(live) == width:
                # A coarser interval containing just one of these leaves
                # isolates the same ray. Its larger bend improves precision.
                rays, intervals = [], []
                for side, index, _, _ in live:
                    ray = None
                    for branch, j, depth, gap in history:
                        if branch != side or index >> (level - depth) != j:
                            continue
                        children = sum(s == side and k >> (level - depth) == j
                                       for s, k, _, _ in live)
                        if children == 1 and (ray is None or max(abs(gap)) > max(abs(ray))):
                            ray = gap
                    rays.append(ray / max(abs(ray)))
                    intervals.append(dict(side=side, lo=index / 2**level, hi=(index + 1) / 2**level))
                basis = np.eye(width)
                odd = np.stack([observe(e) - observe(-e) for e in basis], axis=1)
                return np.stack(rays, axis=1), odd, dict(
                    attempt=attempt + 1, counts=trials, endpoints=[p.tolist() for p in points],
                    depth=level, intervals=intervals)
            if not live or len(live) > width:
                break
            current = following
    raise ValueError(f"Unable to isolate {width} distinct bends. Active interval counts {trials}")


def capture(query, width, mode, seed=SCAN_SEED, max_depth=18, retries=4):
    """Return a self-contained transcript of external queries and responses."""
    rows = []
    def record(x):
        values = query(x.copy())
        if mode == "exact":
            y = np.array([Fraction(v) for v in values], dtype=object)
            saved = [str(v) for v in y]
        else:
            y = np.asarray(values, dtype=mode).astype(np.float64)
            if not np.isfinite(y).all():
                raise ValueError("Nonfinite teacher response")
            saved = y.tolist()
        if y.shape != (width,):
            raise ValueError("Invalid teacher response dimensions")
        rows.append([x.tolist(), saved])
        return y

    _scan(record, width, mode, seed, max_depth, retries)
    return dict(width=width, mode=mode, seed=seed, max_depth=max_depth, retries=retries, rows=rows)


def solve_exact(b, odd):
    """Solve B A = odd by fraction-free elimination and exact back substitution."""
    n = len(b)
    rows = []
    for row in np.concatenate((b, odd), axis=1):
        den = lcm(*(x.denominator for x in row))
        rows.append([x.numerator * (den // x.denominator) for x in row])
    prev = 1
    for k in range(n):
        pivot = next((i for i in range(k, n) if rows[i][k]), None)
        if pivot is None:
            raise ValueError("Recovered output directions are linearly dependent")
        rows[k], rows[pivot] = rows[pivot], rows[k]
        head = rows[k]
        for i in range(k + 1, n):
            row = rows[i]
            factor = row[k]
            for j in range(k + 1, 2 * n):
                row[j], rem = divmod(head[k] * row[j] - factor * head[j], prev)
                if rem:
                    raise ArithmeticError("Inexact division")
            row[k] = 0
        prev = head[k]
    result = np.empty((n, n), dtype=object)
    for i in reversed(range(n)):
        rhs = np.array(rows[i][n:], dtype=object)
        for j in range(i + 1, n):
            rhs = rhs - rows[i][j] * result[j]
        result[i] = [Fraction(x, rows[i][i]) for x in rhs]
    if not np.array_equal(b @ result, odd):
        raise ArithmeticError("Failed exact product identity")
    return result


def identify(transcript):
    """Replay the adaptive scan using the saved input-output pairs alone."""
    mode = transcript["mode"]
    rows = iter(transcript["rows"])
    def replay(x):
        item = next(rows, None)
        if item is None or not np.array_equal(item[0], x):
            raise ValueError("Incomplete or misordered observations")
        if len(item[1]) != transcript["width"]:
            raise ValueError("Invalid response width")
        if mode == "exact":
            return np.array([Fraction(v) for v in item[1]], dtype=object)
        y = np.asarray(item[1], dtype=np.float64)
        if not np.isfinite(y).all() or y.shape != x.shape:
            raise ValueError("Invalid recorded response")
        return y

    right, odd, info = _scan(replay, transcript["width"], mode, transcript["seed"],
                             transcript["max_depth"], transcript["retries"])
    if next(rows, None) is not None:
        raise ValueError("Unexpected additional observations")
    if mode == "exact":
        left = solve_exact(right, odd)
        # Recheck the crossing of the inferred row on its certified interval.
        ends = np.array(transcript_points(info), dtype=object)
        for i, leaf in enumerate(info["intervals"]):
            s = leaf["side"]
            a, b = left[i] @ ends[s], left[i] @ ends[s + 1]
            l, h = Fraction(leaf["lo"]), Fraction(leaf["hi"])
            if (a + l * (b-a)) * (a + h * (b-a)) >= 0:
                raise ValueError("Recovered crossing lies outside its witness interval")
    else:
        left = np.linalg.solve(right, odd)
    info["queries"] = len(transcript["rows"])
    return left, right, info


def transcript_points(info):
    return [[Fraction(v) for v in x] for x in info["endpoints"]]


def compile_observations(path, folder):
    """Load one transcript, compile the two local programs and save them."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    a, b, info = identify(data)
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    if data["mode"] == "exact":
        ExactProgram.from_maps(a, b).save(folder / "exact_ring.json")
    program = Program.chain(compile_map(m.astype(np.float64)) for m in (a, b))
    program.save(folder / "oscillator.npz")
    (folder / "scan.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return info


def run(program, x, dtype=np.float64, rectify=True):
    """Period of local turns with a single site-local rectifier mask on the tape."""
    if program.count != 2:
        raise ValueError("A ReLU program has two rotation meshes")
    tape = program.tape(dtype)
    gate = np.zeros(program.period, dtype=bool)
    gate[program.period // 2 - 1] = rectify
    state = np.array(x, dtype=dtype, copy=True)
    if state.ndim == 0 or state.shape[-1] != program.width:
        raise ValueError("Bad input dimensions")
    for _ in range(program.period):
        state, tape = tick(state, tape)
        if gate[0]:
            np.maximum(state, 0, out=state)
        gate = np.roll(gate, -1)
    return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    result = compile_observations(args.observations, args.folder)
    print("Compiled", result["queries"], "observations at depth", result["depth"])
