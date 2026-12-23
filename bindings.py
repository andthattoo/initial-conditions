"""Two-address copying probes with paired interventions for Experiment 02.

Each group has four rows, ordered A original, A edited, B original, B edited.
The edit replaces only the stored successor at A. The final two tokens select
the query. The target follows the earlier occurrence of that exact pair.
"""
import re

import numpy as np


def _schedule(counts, rng):
    """Balance shared suffix, storage order and near/far delays per split."""
    for split_id, (split, count) in enumerate(zip(("train", "val", "test"), counts)):
        for i in rng.permutation(count).tolist():
            hard = bool(i % 2)
            offset = 4 * split_id
            near = 20 + offset + 12 * (i // 4 % 3)
            far = 68 + offset + 12 * ((i // 4 + i // 12) % 3)
            # If the last cue token is at 127 - gap, its successor is at 128 - gap.
            positions = (128 - near, 128 - far)
            if (i // 2) % 2:
                positions = positions[::-1]
            yield split, hard, positions


def _addresses(alphabet, plan, rng):
    """Reserve every address before filling any distractors."""
    reserved = set()
    addresses = []
    for _, hard, _ in plan:
        for _attempt in range(1000):
            a, b, c, d = rng.choice(alphabet, size=4, replace=False).tolist()
            if hard:
                d = b
            pair = ((a, b), (c, d))
            if reserved.isdisjoint(pair):
                reserved.update(pair)
                addresses.append(pair)
                break
        else:
            raise ValueError("Too many addresses for the shared alphabet")
    return addresses, reserved


def _variants(alphabet, addresses, positions, reserved, rng):
    """Fill all roles from one pool, excluding accidental address matches."""
    variants = np.full((4, 128), -1, dtype=np.int64)
    for query, (address, pos) in enumerate(zip(addresses, positions)):
        variants[:, pos-2:pos] = address
        variants[2*query:2*query+2, -2:] = address

    used = set(addresses[0] + addresses[1])
    pool = [t for t in rng.permutation(alphabet).tolist() if t not in used]
    for i in range(126):
        if variants[0, i] >= 0:
            continue
        # Both left and right neighbours can differ across the four rows.
        left = set(variants[:, i-1].tolist()) if i else set()
        right = set(variants[:, i+1].tolist())
        # -1 is an unfilled neighbour. Its pair will be checked when filled.
        slices = (slice(0, 4, 2), slice(1, 4, 2)) if i == positions[0] else (slice(None),)
        for rows in slices:
            for t in reversed(pool):
                if any((u, t) in reserved for u in left):
                    continue
                if any((t, u) in reserved for u in right):
                    continue
                variants[rows, i] = t
                pool.remove(t)
                break
            else:
                raise ValueError("No unused distractor fits the reserved addresses")
    return variants


def make_bindings(tokenizer, seed=2027, counts=(384, 96, 192)):
    """Create 128-token inputs and evaluation metadata. Only ids drive the model.

    counts gives groups per split. All four variants of a group stay together.
    positions[row, query] indexes the earlier successor, where 0 means A and
    1 means B. In hard groups both cues end with the same word. Train, validation
    and test have disjoint addresses and delays. Individual words recur between
    groups and roles. No successor is appended after the final query.
    """
    if len(counts) != 3 or min(counts) < 0 or sum(counts) == 0:
        raise ValueError("Provide three nonnegative group counts with a positive total")
    rng = np.random.default_rng(seed)
    symbols = sorted({idx for word, idx in tokenizer.get_vocab().items()
                      if 0 <= idx < 15000 and re.fullmatch("Ġ[a-z]{3,8}", word)})
    if len(symbols) < 192:
        raise ValueError("Need at least 192 common single-token lowercase words")
    alphabet = np.sort(rng.choice(symbols, size=192, replace=False))
    plan = list(_schedule(counts, rng))
    addresses, reserved = _addresses(alphabet, plan, rng)
    ids = np.concatenate([_variants(alphabet, pair, pos, reserved, rng)
                          for pair, (_, _, pos) in zip(addresses, plan)])
    names, hard, positions = zip(*plan)
    group = np.repeat(np.arange(len(plan), dtype=np.int64), 4)
    query = np.tile([0, 0, 1, 1], len(plan))
    swap = np.tile([0, 1, 0, 1], len(plan))
    positions = np.repeat(np.asarray(positions, dtype=np.int64), 4, axis=0)
    rows = np.arange(len(ids))
    target = ids[rows, positions[rows, query]]
    return dict(ids=ids, split=np.repeat(names, 4), group=group, query=query,
                swap=swap, hard=np.repeat(hard, 4), positions=positions,
                target=target, alphabet=alphabet)
