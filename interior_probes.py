"""Causal copy probes with four interior queries per 128-token sequence."""

import numpy as np


def _schedule(rng):
    # Positions of the second query words, one in each quarter of the sequence.
    at = rng.integers([20, 42, 67, 99], [32, 64, 96, 127])
    # Each triple has one or more intervening filler words before the next.
    centers = list(at)
    stored = []
    for t in at:
        # Keep A the earliest write. Other writes can precede earlier queries.
        lower = stored[0] + 4 if stored else 1
        choices = [c for c in range(lower, t - 7) if all(abs(c - j) >= 4 for j in centers)]
        c = int(rng.choice(choices))
        centers.append(c)
        stored.append(c)
    return at, np.asarray(stored) + 1


def _fill(alphabet, pairs, at, storage, forbidden, rng):
    # Both variants share all the filler tokens. No filler can introduce another
    # group's query address or any excluded pair, even next to an edited token.
    for _ in range(32):
        rows = np.full((2, 128), -1, dtype=np.int64)
        for pair, t, s in zip(pairs, at, storage):
            rows[:, t-1:t+1] = pair
            rows[:, s-2:s] = pair
        used = set(pairs.ravel())
        pool = [x for x in rng.permutation(alphabet).tolist() if x not in used]
        for j, (t, s) in enumerate(zip(at, storage)):
            for variant in ([0, 1] if j == 0 else [slice(None)]):
                word = next((x for x in reversed(pool) if (pairs[j, 1], x) not in forbidden), None)
                if word is None:
                    raise ValueError("No admissible successor for the reserved cue")
                rows[variant, s] = rows[variant, t+1] = word
                pool.remove(word)
        for i in np.flatnonzero(rows[0] < 0):
            left = set(rows[:, i-1]) if i else set()
            right = set(rows[:, i+1]) if i < 127 else set()
            for word in reversed(pool):
                if any((u, word) in forbidden for u in left):
                    continue
                if any((word, u) in forbidden for u in right):
                    continue
                rows[:, i] = word
                pool.remove(word)
                break
            else:
                break
        else:
            return rows
    raise ValueError("Cannot fill the paired contexts without a forbidden cue")


def make_interior(alphabet, excluded, groups=256, seed=6128):
    """Emit original and edited rows for each group of four independent cues.

    Only ids go into the model. Gather predictions at zero-based indices at,
    before the answer at at+1 enters the causal prefix. The earlier occurrences
    of the answer are at storage. Later queries have seen earlier answers.
    The second row changes A's stored successor and the answer following A.
    Reserve all earlier query pairs in excluded, without excluding every
    distractor bigram from earlier datasets. Words are reused across groups.
    """
    alphabet = np.asarray(alphabet, dtype=np.int64)
    if (alphabet.ndim != 1 or len(alphabet) < 117 or len(np.unique(alphabet)) != len(alphabet)
            or np.any(alphabet < 0) or groups < 1):
        raise ValueError("Need a positive group count and at least 117 distinct nonnegative IDs")
    rng = np.random.default_rng(seed)
    forbidden = set(map(tuple, excluded))
    addresses = []
    # Eight distinct words per row prevent collisions within and between cues.
    for _ in range(groups):
        for attempt in range(4096):
            pairs = rng.choice(alphabet, 8, replace=False).reshape(4, 2)
            if forbidden.isdisjoint(map(tuple, pairs)):
                forbidden.update(map(tuple, pairs))
                addresses.append(pairs)
                break
        else:
            raise ValueError("Insufficient unreserved addresses")
    ids = np.empty((2*groups, 128), dtype=np.int64)
    at = np.empty((2*groups, 4), dtype=np.int64)
    storage = np.empty_like(at)
    for i, pairs in enumerate(addresses):
        sl = slice(2*i, 2*i+2)
        q, s = _schedule(rng)
        at[sl], storage[sl] = q, s
        ids[sl] = _fill(alphabet, pairs, q, s, forbidden, rng)
    target = np.take_along_axis(ids, storage, axis=1)
    return dict(ids=ids, at=at, target=target, storage=storage,
                group=np.repeat(np.arange(groups), 2), alphabet=alphabet.copy())
