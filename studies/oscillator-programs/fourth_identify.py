"""Rebuild a candidate four-ReLU program solely from observed input-output vectors."""
import argparse
import json
from pathlib import Path

import numpy as np

from adaptive_discover import recover_prefix
from deep_relu_identify import Observations
from fourth_bound import OpenCone, _branch, _budget, _input
from fourth_complete import Data, slices, target
from fourth_exact import reconstruct
from fourth_scan import bits, follow, refine, scan_all
from fourth_search import output_search
from recursive_relu_identify import local_map
from recursive_relu_lattice import ExactProgram, compile_turns
from recursive_relu_scan import chord, interior_point


def orient_third(query, bank, g, x):
    """Orient the rows by the presence of a nonzero downstream derivative."""
    jac = local_map(query, x, query(x)).astype(float) / float(query.scale)
    c = np.array(bank.rows, dtype=float)
    gf = g.astype(float)
    slopes = jac @ np.linalg.inv(gf) @ np.linalg.inv(c)
    active = np.linalg.norm(slopes, axis=0) > 1e-8
    side = np.sign(c @ (gf @ x)).astype(int)
    if np.any(side == 0):
        raise ValueError("Degenerate orientation reference")
    return np.where(active, side, -side)


def repair_third(data, bank):
    """Cross missing third-plane fragments using inputs seen by the deeper scan."""
    z = np.maximum(data.h @ data.b.T, 0)
    for i, j in np.argwhere(data.c == 0):
        if bank.rows[i][j]:
            continue
        score = z @ data.c[i]
        valid = z[:, j] > 1e-6
        if not valid.any():
            continue
        high = np.where(valid, score / np.maximum(z[:, j], 1e-8), -np.inf)
        low = np.where(valid, score / np.maximum(z[:, j], .01), np.inf)
        for k in np.argsort(-high)[:4]:
            h, v = data.h[k], data.h[np.argmin(low)]
            x = interior_point(data.ia, h / np.linalg.norm(h))
            y = interior_point(data.ia, v / np.linalg.norm(v))
            for event in chord(data.query, x, y, 10):
                if 90 <= bits(event[-1]) < 148:
                    bank.add(data.query, event)
            if bank.rows[i][j]:
                break


def challenge(data, maps):
    """Ask the current candidate for potentially missed input regions.

    These bounds operate strictly on the inferred maps. They are separate
    from the independent private verification after export.
    """
    _, b, c, d, _ = maps
    trials = []
    for i, j in np.argwhere(~data.known):
        try:
            _branch(*_input(b, c, d[i]), int(j), _budget())
        except OpenCone as failure:
            # At the boundary, push slightly into the positive side.
            h = failure.point
            grad = (data.c[j] * (data.b @ h >= -1e-10)) @ data.b
            for delta in (1e-6, 1e-5, 1e-4, .001):
                data.add(np.maximum(h + delta * grad, 1e-7))
            trials.append([int(i), int(j)])
    if trials:
        data.measure("challenge")
        data.enrich()
    return trials


def observe(query, masked=False, progress=None):
    if not query.exact:
        raise ValueError("The four-layer probe policy requires exact observations")
    a, g, _, events, info = recover_prefix(query)
    print("Prefix", query.count, flush=True)
    orientation = orient_third
    if masked:
        from fourth_masked import impossible, masked_region, orient_masked
        info["all_positive_obstruction"] = impossible(a, g)
        if progress is not None:
            progress["all_positive_obstruction"] = info["all_positive_obstruction"]
        full = scan_all(query, a, g, regions=masked_region)
        if progress is not None:
            progress["active_second"] = int(np.sum(g.astype(float) @ full[0][0] > 0))
        orientation = orient_masked
    else:
        full = scan_all(query, a, g)
    info.update(full_queries=query.count, full_normals=len(full[1]), full_rays=len(full[2]))
    bank, rays = follow(query, a, g, events, full, rounds=6 if masked else 2)
    if progress is not None:
        progress.update(third_rows=len(bank.rows), initial_rays=len(rays))
    if len(bank.rows) != len(a):
        raise ValueError(f"Unresolved third layer, {len(bank.rows)} fragments")
    info.update(third_initial=int(np.count_nonzero(bank.rows)), fragment_queries=query.count)
    info["refinement"] = refine(query, a, g, bank, rays)
    info.update(third_refined=int(np.count_nonzero(bank.rows)), initial_rays=len(rays))
    signs = orientation(query, bank, g, full[0][0])
    c = np.array(bank.rows, dtype=float) * signs[:, None]
    samples, stats = output_search(query, a, g, c, rays)
    info.update(discovery=stats, output_directions=len(rays), direction_queries=query.count)
    if len(rays) != len(a):
        raise ValueError(f"Only {len(rays)} independent output directions")
    e = np.stack(list(rays), axis=1)
    witnesses = [ev for group in bank.evidence for ev in group] + list(rays.values())
    samples.extend((ev[k], ev[k+2]) for ev in witnesses for k in (0, 1))
    data = Data(query, a, g, c, e, samples)
    data.measure("initial")
    data.enrich()
    target(data, 1)
    target(data, 2)
    if np.any(data.c == 0):
        # The downstream linear equations can expose mistakes in earlier
        # zero fills. Revisit those entries with the expanded input pool.
        repair_third(data, bank)
    signs = orientation(query, bank, g, full[0][0])
    c = np.array(bank.rows, dtype=object) * signs.astype(object)[:, None]
    info["third_final"] = int(np.count_nonzero(c))
    data.c = c.astype(float)
    data.measure("prefix-repair")
    if data.history[-1]["residual"] > 1e-7:
        raise ValueError("Fourth-layer equations inconsistent after prefix repair")
    target(data, 3, starts=128)
    target(data, 4, starts=128)
    slices(data, nodes=500)
    maps = reconstruct(a, g, c, e, data)
    info["challenges"] = challenge(data, maps)
    if info["challenges"]:
        maps = reconstruct(a, g, c, e, data)
    info.update(queries=query.count, history=data.history,
                unseen=np.argwhere(~data.known).tolist(),
                unseen_third=np.argwhere(data.c == 0).tolist(),
                equation_ranks=data.ranks.tolist())
    return maps, info


def identify(query, folder):
    maps, info = observe(query)
    if query.count != len(query.rows):
        raise ValueError("Unused records")
    folder.mkdir(exist_ok=True, parents=True)
    ExactProgram.from_maps(*maps).save(folder / "exact_ring.json")
    compile_turns(*(m.astype(float) for m in maps)).save(folder / "oscillator.npz")
    (folder / "scan.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print("Exported", info["queries"], "queries, unobserved", info["unseen"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    identify(Observations.load(folder / "observations.json.gz"), folder)
