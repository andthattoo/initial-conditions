"""Identify the third layer and collect isolated changes of the ten-logit map."""
from collections import defaultdict

import numpy as np

from adaptive_discover import recover_prefix, concentrated
from deep_relu_scan import normalize
from fourth_identify import orient_third
from fourth_scan import bits, Fragments, scan_all, refine
from fourth_search import pulses
from recursive_relu_scan import chord, interior_point, sparse_targets


def key(event):
    return tuple(normalize(event[-1], True))


def prefix(query):
    a, g, _, events, info = recover_prefix(query)
    print("first two", query.count, flush=True)
    full = scan_all(query, a, g)
    points, ns, rays, ev = full
    bank = Fragments(g)
    ia = np.linalg.inv(a.astype(float))
    b = g.astype(float) @ ia
    rng = np.random.default_rng(20003)
    collected = [e for e in ev if bits(e[-1]) < 90]

    def add(e):
        size = bits(e[-1])
        if size < 90:
            rays[key(e)] = e
            collected.append(e)
        elif size < 148:
            bank.add(query, e)

    for e in ns + events:
        add(e)
    info.update(all_open=len(ns), all_open_queries=query.count)
    for k in range(2):
        targets = sparse_targets(b) if k == 0 else concentrated(b, rng, k-1)
        for h in targets:
            x = interior_point(ia, h)
            for e in chord(query, x, points[rng.integers(len(points))], 9):
                add(e)
    if len(bank.rows) != len(a):
        raise ValueError(f"Unresolved third layer with {len(bank.rows)} rows")
    bank.lock_order = True
    info["third_partial"] = int(np.count_nonzero(bank.rows))
    refine(query, a, g, bank, rays)
    signs = orient_third(query, bank, g, points[0])
    c = np.array(bank.rows, dtype=object) * signs.astype(object)[:, None]
    info.update(third=int(np.count_nonzero(c)), third_queries=query.count, initial_rays=len(rays))
    print("third map", info["third"], "rays", len(rays), query.count, flush=True)
    return a, g, c, points, collected, info


def explore(query, a, g, c, points, collected, rounds=2):
    ia = np.linalg.inv(a.astype(float))
    b = g.astype(float) @ ia
    rng = np.random.default_rng(21003)
    groups = defaultdict(list)
    for e in collected:
        groups[key(e)].append(e)
    for stage in range(rounds):
        h = pulses(b, c.astype(float), rng, stage)
        # One maximizer per source. Avoid relying on inversion of the readout.
        for j, v in enumerate(h[stage % 5::5]):
            x = interior_point(ia, v)
            y = points[rng.integers(len(points))]
            for e in chord(query, x, y, 9):
                if bits(e[-1]) < 90:
                    groups[key(e)].append(e)
        print("search", stage, len(groups), query.count, flush=True)
    return groups
