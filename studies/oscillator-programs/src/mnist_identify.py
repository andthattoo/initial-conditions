"""Compile Experiment 21 from adaptive observations of ten scores alone."""
import argparse
import json
from pathlib import Path

import numpy as np

from mnist_jumps import fragments
from mnist_lattice import ExactProgram, compile_turns
from mnist_queries import Queries, lift
from mnist_residual import finish
from mnist_switches import prefix, explore
from mnist_tail import complete
from recursive_relu_identify import integer_rows
from relu_identify import solve_exact


def identify(query, folder):
    a, g, c, points, collected, info = prefix(query)
    groups = explore(query, a, g, c, points, collected)
    info.update(switch_rays=len(groups), switch_queries=query.count,
                switches=[len(group) for group in groups.values()])
    d, e, known = fragments(query, g, c, groups)
    info.update(jump_queries=query.count, direct=int(known.sum()),
                direct_by_row=known.sum(1).tolist())
    print("Slope jumps", info["direct"], query.count, flush=True)
    d = complete(query, a, g, c, d, e, groups, known, info)
    info.update(tail_queries=query.count)
    d, e = finish(query, a, g, c, d, e, info)
    info.update(output_directions=e.shape[1], residual_queries=query.count)
    # G = B A on the fully positive first cone of the 32-pixel subspace.
    ai, da = integer_rows(a)
    gi, dg = integer_rows(g)
    b = solve_exact(ai.T, gi.T).T * np.asarray(da, dtype=object)
    b = b / np.asarray(dg, dtype=object)[:, None]
    full = lift(query, a)
    info.update(queries=query.count, lift_queries=query.count-info["residual_queries"])
    if query.count != len(query.rows):
        raise ValueError("Unused observations")
    maps = full, b, c, d, e
    ExactProgram.from_maps(*maps).save(folder / "exact_ring.json")
    compile_turns(*maps).save(folder / "oscillator.npz")
    (folder / "scan.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print("Exported", query.count, "queries", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    out = parser.parse_args().folder
    identify(Queries.load(out / "observations.json.gz"), out)
