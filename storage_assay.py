"""Probe storage at A while freezing each head's observed final query."""
import numpy as np


def interventions(data, trace, values, indices):
    """Return final-position patches for A and B queries in the requested order.

    The other row of each pair changes only A's successor. Exchange its
    post-RoPE key, its value, or both at that one position. Carry through the
    observed difference between Qwen's fused output and explicit replay.
    teacher_swap exchanges the complete writes, including contextual effects.
    """
    ix = np.asarray(indices, dtype=np.int64)
    alt = ix ^ 1
    pos = data["positions"][ix, 0]
    if not np.array_equal(pos, data["positions"][alt, 0]):
        raise ValueError("A must occupy the same position in both rows")
    write = trace["write"][ix]
    heads = np.arange(write.shape[1])
    where = (np.arange(len(ix))[:, None], heads, pos[:, None])
    dk = trace["keys"][alt, :, 0].astype(np.float64) - trace["keys"][ix, :, 0]
    delta = (trace["query"][ix] * dk).sum(-1) / np.sqrt(write.shape[-1])

    # log p differs from the original scaled dot products by one shared
    # constant. Keep the full tail even if the largest float32 p rounded to 1.
    prob = trace["attention"][ix].astype(np.float64)
    if np.any(prob[where] <= 0):
        raise ValueError("Stored attention underflowed at the intervention site")
    with np.errstate(divide="ignore"):
        logits = np.log(prob)
    logits[where] += delta
    new = np.exp(logits - logits.max(-1, keepdims=True))
    new /= new.sum(-1, keepdims=True)

    # Batch the memory-mapped V array to avoid materializing all prefixes.
    key = np.empty_like(write, dtype=np.float64)
    for start in range(0, len(ix), 32):
        s = slice(start, start+32)
        key[s] = np.einsum("bht,bhtd->bhd", new[s], values[ix[s]])
    key += write.astype(np.float64) - trace["replay"][ix]
    dv = (values[alt[:, None], heads, pos[:, None]].astype(np.float64)
          - values[ix[:, None], heads, pos[:, None]])
    return {
        "key_swap": key.astype(np.float32),
        "value_swap": (write + prob[where][..., None] * dv).astype(np.float32),
        "kv_swap": (key + new[where][..., None] * dv).astype(np.float32),
        "teacher_swap": trace["write"][alt].astype(np.float32),
    }
