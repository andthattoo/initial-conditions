"""Fresh, paired test contexts on the frozen Experiment 02 vocabulary."""
import numpy as np

from bindings import _schedule, _variants


def _unseen_pairs(original, alphabet, plan, rng):
    """Reserve two novel addresses per group, including no prior filler matches."""
    x = original["ids"]
    seen = set(zip(x[:, :-1].ravel(), x[:, 1:].ravel()))
    reserved = set(map(tuple, x[:, -2:]))
    available = np.array([(a, b) for a in alphabet for b in alphabet
                          if a != b and (a, b) not in seen])
    if len(available) < 2 * len(plan):
        raise ValueError("Too few unseen addresses for the requested group count")
    pairs = []
    for _, shared, _ in plan:
        left, right = available.T
        for _attempt in range(1000):
            i = rng.integers(len(available))
            a, b = available[i]
            if shared:
                options = np.flatnonzero((right == b) & (left != a))
            else:
                options = np.flatnonzero((left != a) & (left != b) &
                                         (right != a) & (right != b))
            if len(options):
                j = rng.choice(options)
                pair = ((a, b), tuple(available[j]))
                pairs.append(pair)
                reserved.update(pair)
                available = np.delete(available, [i, j], axis=0)
                break
        else:
            raise ValueError("No compatible pair of unseen addresses")
    return pairs, reserved


def fresh_bindings(original, seed=7301, groups=256):
    """Produce test quartets in A, edited A, B, edited B order.

    Draw all groups in one call so consecutive 256-group blocks have disjoint
    addresses. The delay and shared-ending schedule restarts for each block.
    All words are from the original alphabet. Each query pair is absent even
    among adjacent distractor tokens in the original sequences.
    """
    if groups < 1:
        raise ValueError("Need at least one group")
    rng = np.random.default_rng(seed)
    alphabet = np.asarray(original["alphabet"]).copy()
    plan = [entry for start in range(0, groups, 256)
            for entry in _schedule((0, 0, min(groups-start, 256)), rng)]
    pairs, reserved = _unseen_pairs(original, alphabet, plan, rng)
    ids = np.concatenate([_variants(alphabet, pair, pos, reserved, rng)
                          for pair, (_, _, pos) in zip(pairs, plan)])
    split, hard, positions = zip(*plan)
    group = np.repeat(np.arange(groups), 4)
    query = np.tile([0, 0, 1, 1], groups)
    swap = np.tile([0, 1, 0, 1], groups)
    positions = np.repeat(np.asarray(positions, dtype=np.int64), 4, axis=0)
    rows = np.arange(len(ids))
    target = ids[rows, positions[rows, query]]
    return dict(ids=ids, split=np.repeat(split, 4), group=group, query=query,
                swap=swap, hard=np.repeat(hard, 4), positions=positions,
                target=target, alphabet=alphabet)
