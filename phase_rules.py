"""Short phase laws for 192 symbols. Analytic banks generate only requested rows."""
from dataclasses import dataclass
import struct
import numpy as np


HEADER = struct.Struct("<4sBBH")
RULES = ("fourier", "poly31", "perm31", "cubic37", "seeded")
ANALYTIC = RULES[:-1]
MODULI = (192,31,31,37,0)


def phase_indices(rule, tokens, role, width=32):
    """Integer exponents of a root of unity. Role 0 is value, 1 is cue."""
    k = np.arange(width, dtype=np.int64)
    t = np.asarray(tokens, dtype=np.int64)[...,None]
    if rule == "fourier":
        return (t*k)%192
    if rule in ("poly31","perm31"):
        b, a = np.divmod(t, 31)
        if role and rule=="poly31":
            return (a*k**3 + b*k**4)%31
        if role:
            k = k**7 % 31
        return (a*k + b*k**2)%31
    if rule=="cubic37":
        b, a = np.divmod(t, 32)
        return ((a*k**3 + 6*b*k**2) if role else (a*k+b*k**2)) % 37
    raise ValueError(f"Unknown analytic phase rule: {rule}")


@dataclass(frozen=True)
class Bank:
    rule: str
    role: int
    width: int = 32

    def __len__(self):
        return 192

    def __getitem__(self, rows):
        if isinstance(rows,slice):
            rows = np.arange(len(self))[rows]
        ids = np.asarray(rows)
        if np.any((ids<0)|(ids>=len(self))):
            raise IndexError("Unknown symbol")
        phases = phase_indices(self.rule,ids,self.role,self.width)
        period = MODULI[RULES.index(self.rule)]
        return np.exp((2j*np.pi/period)*phases).astype(np.complex64)

    def scores(self, x):
        """Generate 32 candidate vectors at a time. Never cache a dense codebook."""
        out = np.empty((len(x),len(self)), dtype=np.float32)
        for start in range(0,len(self),32):
            sl = slice(start,start+32)
            out[:,sl] = np.abs(x @ self[sl].conj().T)
        return out


@dataclass(frozen=True)
class PhaseRule:
    rule: str
    seed: int = 0

    def __post_init__(self):
        if self.rule not in RULES or (self.rule!="seeded" and self.seed):
            raise ValueError("Invalid phase specification")

    @property
    def packed(self):
        index = RULES.index(self.rule)
        return np.frombuffer(HEADER.pack(b"LBP1",index,MODULI[index],self.seed),dtype=np.uint8)

    @classmethod
    def unpack(cls, payload):
        if payload.dtype!=np.uint8 or payload.shape!=(HEADER.size,):
            raise ValueError("Invalid phase rule payload")
        magic, index, modulus, seed = HEADER.unpack(payload)
        if magic!=b"LBP1" or index>=len(RULES) or MODULI[index]!=modulus:
            raise ValueError("Unknown phase rule payload")
        return cls(RULES[index],seed)

    def banks(self, width):
        if width!=32 or self.rule=="seeded":
            raise ValueError("Analytic rules require 32 channels")
        return Bank(self.rule,0,width), Bank(self.rule,1,width)

    def resolve(self, table, width):
        if len(table.shape)!=3 or table.shape[0]!=192 or width!=32:
            raise ValueError("These phase laws are for 192 symbols and 32 channels")
        if self.rule=="seeded":
            from phase_memory import codes
            return codes(table[:],width,self.seed)
        return self
