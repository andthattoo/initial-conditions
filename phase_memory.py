"""Token-only copy surrogate. No Torch, model hooks or query-position hints.

Each ring site has two banks of damped complex oscillators. One stores
successor codes, the other binds those codes to the first word of the cue.
The independently addressable sites correspond to the second word.
"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np


def dictionary(ids, values, n):
    """Mean Qwen value per token and head. Call on the training prefix only."""
    total = np.zeros((n, values.shape[1], values.shape[-1]), dtype=np.float64)
    count = np.zeros(n, dtype=int)
    for start in range(0, len(ids), 64):
        x = ids[start:start+64, 1:].reshape(-1)
        v = values[start:start+64, :, 1:].transpose(0,2,1,3)
        v = v.reshape(len(x), -1).astype(np.float32)
        # Aggregate identical tokens before adding to the running sum.
        order = np.argsort(x)
        keys, offset, freq = np.unique(x[order], return_index=True, return_counts=True)
        total[keys] += np.add.reduceat(v[order], offset, axis=0).reshape(len(keys), *total.shape[1:])
        count[keys] += freq
    if np.any(count == 0):
        raise ValueError("A token never occurred in training")
    means = total / count[:, None, None]
    return (means - means.mean(axis=0)).astype(np.float32)


def codes(table, width, seed):
    """Circular features of observed value prototypes. Independent binding phases."""
    rng = np.random.default_rng(seed)
    scaled = table / np.sqrt(np.mean(table**2, axis=(0, 2), keepdims=True) + 1e-12)
    z = scaled.reshape(len(table), -1)
    # A nested code for all tested channel counts.
    directions = rng.standard_normal((width, 2, z.shape[1]))
    pairs = z @ directions.reshape(width * 2, -1).T
    v = pairs[:, 0::2] + 1j*pairs[:, 1::2]
    v = v / np.maximum(np.abs(v), 1e-10)
    cue = np.exp(2j*np.pi*np.random.default_rng(seed+1).random((width, len(table)))).T
    return np.stack((v, cue), axis=0).astype(np.complex64)


def tokenize(ids, alphabet):
    x = np.searchsorted(alphabet, ids)
    if np.any(x >= len(alphabet)) or not np.array_equal(alphabet[x], ids):
        raise ValueError("Token outside this experiment's alphabet")
    return x


@dataclass(frozen=True)
class Law:
    width: int
    omega: float
    coupling: float
    decay: float = 1.0

    def __post_init__(self):
        if not (0 <= self.coupling <= .5 and 0 < self.decay <= 1 and self.width >= 1):
            raise ValueError("Unstable ring parameters")

    @property
    def pole(self):
        return np.complex64(self.decay * np.exp(1j*self.omega))

    def advance(self, z, axis):
        k = self.coupling
        if k:
            z = (1-2*k)*z + k*(np.roll(z, 1, axis=axis) + np.roll(z, -1, axis=axis))
        return self.pole * z


def banks(code, width):
    if hasattr(code, "banks"):
        return code.banks(width)
    return code[:, :, :width]


def match_scores(x, val):
    if hasattr(val, "scores"):
        return val.scores(x)
    return np.abs(x @ val.conj().T)


def stream(x, code, law, edit=None):
    """Reference recurrence with no token history beyond the first ID and last two."""
    val, cue = banks(code, law.width)
    rows = np.arange(len(x))
    z = np.zeros((len(x), len(val), 2, law.width), dtype=np.complex64)
    prev = prev2 = None
    for t, token in enumerate(x.T):
        z = law.advance(z, 1)
        if prev2 is not None:
            # Optional causal intervention. Only the value impulse changes,
            # leaving the original input and all later address updates intact.
            value = token if edit is None else np.where(edit[0] == t, edit[1], token)
            z[rows, prev, 0] += val[value]
            z[rows, prev, 1] += val[value] * cue[prev2]
        prev2, prev = prev, token
    return z[rows, prev]


def terminal(x, code, law):
    """Equivalent Green function for a fast final-site read during fitting.

    Its kernel depends only on age and ring distance. No stored positions,
    labels or teacher attention enter. Use stream() for actual deployment.
    """
    val, cue = banks(code, law.width)
    kernel = np.zeros((x.shape[1]-2, len(val)), dtype=np.complex64)
    kernel[0, 0] = 1
    for age in range(1, len(kernel)):
        kernel[age] = law.advance(kernel[age-1], 0)
    weights = kernel[np.arange(len(kernel))[::-1], (x[:, -1:] - x[:, 1:-1]) % len(val)]
    y = np.empty((len(x), 2, law.width), dtype=np.complex64)
    for j in range(0, len(x), 128):
        r = slice(j, j+128)
        z = weights[r, :, None] * val[x[r, 2:]]
        y[r, 0] = z.sum(axis=1)
        y[r, 1] = (z * cue[x[r, :-2]]).sum(axis=1)
    return y


def decode(x, state, code, law, unbind=True):
    """Read the strongest bound code, then look for a competing write at that site.

    A single complex coefficient estimates each stored phasor. Fit the two
    coefficients jointly to reduce phase bias when the last word is shared.
    """
    val, cue = banks(code, law.width)
    plain = state[:, 0]
    bound = state[:, 1] * cue[x[:, -2]].conj() if unbind else plain
    scores = match_scores(bound,val)
    first = scores.argmax(axis=1)
    i = np.arange(len(x))
    u = val[first]
    p = (plain * u.conj()).mean(axis=1)
    residual = plain - u*p[:, None]
    scores = match_scores(residual,val) / law.width
    scores[i, first] = 0.
    second = scores.argmax(axis=1)
    w = val[second]
    corr = (u.conj()*w).mean(axis=1)
    q = (residual*w.conj()).mean(axis=1) / np.maximum(1 - abs(corr)**2, 1e-6)
    dual = abs(q) > .45
    q = np.where(dual, q, 0.)
    p = p - corr*q
    # Position is inferred from rotation, with a single period over the window.
    def estimate(t):
        if law.omega == 0:
            return np.zeros(len(x), dtype=np.float32)
        center = (x.shape[1]-1)/2
        a = np.angle(t*np.exp(-1j*law.omega*center))/law.omega + center
        return np.clip(a, 0, x.shape[1]-1).astype(np.float32)
    return dict(first=first, second=second, dual=dual,
                age=estimate(p), age2=np.where(dual, estimate(q), 0.))


def direct(x):
    """Full order-two lookup baseline, also recording the most recent rival."""
    first, second, dual, age, age2 = [], [], [], [], []
    for row in x:
        last, match = {}, {}
        for t in range(2, len(row)):
            last.setdefault(row[t-1], []).append(t)
            match[row[t-2], row[t-1]] = t
        p = match.get(tuple(row[-2:]), -1)
        if p < 0:
            raise ValueError("Direct baseline requires a previously seen two-token cue")
        rival = [a for a in last[row[-1]] if a != p]
        first.append(row[p])
        second.append(row[rival[-1]] if rival else 0)
        dual.append(bool(rival))
        age.append(len(row)-1-p)
        age2.append(len(row)-1-rival[-1] if rival else 0.)
    return {k:np.asarray(v) for k,v in dict(first=first,second=second,dual=dual,
                                             age=age, age2=age2).items()}


def features(x, read):
    """A small shared gain model. Each feature multiplies a token value vector."""
    d = read["dual"].astype(np.float32)
    age = (read["age"]-63.5)/64
    age2 = (read["age2"]-63.5)/64
    one = np.ones_like(d)
    terms = [(read["first"], a) for a in (one, d, age, d*age)]
    terms += [(read["second"], a) for a in (d, d*age2)]
    terms += [(x[:, -1], one), (x[:, -2], one), (x[:, 0], one)]
    return terms, np.stack((one, d, age, d*age2), axis=1)


def apply_readout(x, read, table, gains, bias):
    terms, base = features(x, read)
    y = (base @ bias.reshape(len(bias), -1)).reshape(len(x), *table.shape[1:])
    for j, (token, gain) in enumerate(terms):
        y += gain[:, None, None] * gains[j, :, None] * table[token]
    return y.astype(np.float32)


def fit_readout(x, read, table, y):
    """Learn per-head value gains and four vector offsets by least squares.

    Partial out the offsets first. Only Qwen's training head writes supervise
    the fit. There are no token targets or successor positions here.
    """
    terms, base = features(x, read)
    base = base.astype(float)
    # With rotation disabled the age columns are exact duplicates of the
    # constant and dual indicators up to a scalar. Drop their numerical noise.
    pinv = np.linalg.pinv(base, rcond=1e-8)
    gains, offsets = [], []
    for h in range(table.shape[1]):
        z = np.stack([table[t, h] * gain[:, None] for t,gain in terms], axis=2)
        z = z.reshape(len(x), -1).astype(float)
        y0 = y[:, h].astype(float)
        z0 = z - base @ (pinv @ z)
        z0 = z0.reshape(-1, len(terms))
        rhs = (y0 - base @ (pinv @ y0)).reshape(-1)
        a = np.linalg.lstsq(z0, rhs, rcond=1e-7)[0]
        gains.append(a)
        offsets.append(pinv @ (y0 - z.reshape(len(x), -1, len(terms)) @ a))
    return np.stack(gains, axis=1).astype(np.float32), np.stack(offsets, axis=1).astype(np.float32)


@dataclass
class Memory:
    alphabet: np.ndarray
    code: object  # ndarray or an on-demand PhaseRule
    law: Law
    table: object  # ndarray or a packed row-addressable table
    gains: np.ndarray
    bias: np.ndarray

    def predict(self, ids, sequential=True):
        x = tokenize(np.asarray(ids), self.alphabet)
        code = self.resolved_code()
        z = (stream if sequential else terminal)(x, code, self.law)
        r = decode(x, z, code, self.law)
        y = apply_readout(x, r, self.table, self.gains, self.bias)
        return self.alphabet[r["first"]], y, r

    def resolved_code(self):
        if hasattr(self.code, "resolve"):
            return self.code.resolve(self.table,self.law.width)
        return self.code

    def save(self, path):
        table = getattr(self.table, "packed", self.table)
        code = getattr(self.code, "packed", self.code)
        np.savez(Path(path), alphabet=self.alphabet, code=code, table=table,
                 gains=self.gains, bias=self.bias, **vars(self.law))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            table = z["table"]
            if table.ndim == 1 and table.dtype == np.uint8:
                from packed_values import unpack_table
                table = unpack_table(table)
            code = z["code"]
            if code.ndim == 1:
                from phase_rules import PhaseRule
                code = PhaseRule.unpack(code)
                if len(z["alphabet"])!=192 or z["width"].item()!=32:
                    raise ValueError("Incompatible phase rule dimensions")
            return cls(z["alphabet"], code,
                       Law(**{k:z[k].item() for k in ("width","omega","coupling","decay")}),
                       table, z["gains"], z["bias"])
