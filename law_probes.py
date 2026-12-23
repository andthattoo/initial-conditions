"""Experiment 04. New query addresses on the frozen 192-word alphabet."""
import numpy as np

from fresh_bindings import fresh_bindings


def new_probes(original, fresh, groups=1024, seed=4109):
    """Reserve every earlier query address, allowing earlier filler bigrams.

    The previous generator excludes every adjacent pair of the supplied rows
    and reserves each row's last pair during filler placement. Passing only
    the two-token queries enforces both conditions without excluding unrelated
    pairs that happened to occur among earlier distractors.
    """
    if not np.array_equal(original["alphabet"], fresh["alphabet"]):
        raise ValueError("Both runs must use the same alphabet")
    queries = np.concatenate([d["ids"][:, -2:] for d in (original, fresh)])
    prior = dict(alphabet=original["alphabet"], ids=queries)
    return fresh_bindings(prior, seed=seed, groups=groups)
