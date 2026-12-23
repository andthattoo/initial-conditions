"""Token-indexed harmonic synthesis. No parameters are indexed by vocabulary row.

The stored arrays contain one coefficient vector per shared basis function.
The full-rank case is an invertible recoding control, not a discovery.
"""
import struct
import numpy as np

from packed_values import PackedTable, pack

MAGIC = b"LBH1"
FAMILIES = ("low", "spread", "phase", "zero", "direct_phase", "full", "energy")
HEADER = struct.Struct("<4sBBH4f")
N = 192
WIDTH = 128
HEADS = 4


def basis(ids, family, pairs, order=None):
    """Fixed numeric features of a symbol's index. All rows use the same frequencies."""
    x = np.asarray(ids, dtype=np.int64)
    if np.any((x<0)|(x>=N)):
        raise IndexError("Symbol index outside the tested vocabulary")
    if family=="phase":
        from phase_rules import PhaseRule
        if pairs!=32:
            raise ValueError("Phase control uses 32 channels")
        z = PhaseRule("poly31").banks(32)[0][x]
        return np.concatenate([z.real,z.imag], axis=-1).astype(float)
    if not 1<=pairs<=95:
        raise ValueError("Expected 1..95 harmonic pairs")
    f = np.arange(pairs)
    if family=="spread":
        f = (37*f)%95
    elif family=="energy":
        f = np.asarray(order, dtype=np.int64)
        if f.shape!=(pairs,) or np.any((f<0)|(f>=95)) or len(np.unique(f))!=pairs:
            raise ValueError("Invalid frequencies")
    elif family not in ("low","full"):
        raise ValueError("Unknown basis")
    angles = (2*np.pi/N)*((x[...,None]*(f+1))%N)
    phi = np.concatenate((np.cos(angles),np.sin(angles)),axis=-1)*np.sqrt(2/N)
    if family=="full":
        if pairs!=95:
            raise ValueError("Complete Fourier basis requires 95 pairs")
        extra = np.stack((np.ones_like(x),1.-2*(x%2)),axis=-1)/np.sqrt(N)
        phi=np.concatenate((phi,extra),axis=-1)
    return phi


class ValueLaw:
    """Lazily generate requested 4 × 128 outputs using a shared spectral expansion."""
    shape = (N, HEADS, WIDTH)

    def __init__(self, payload):
        if payload.ndim!=1 or payload.dtype!=np.uint8 or len(payload)<HEADER.size:
            raise ValueError("Invalid value law")
        magic,index,pairs,n,*gains=HEADER.unpack_from(payload)
        if magic!=MAGIC or index>=len(FAMILIES) or n!=N or not np.isfinite(gains).all():
            raise ValueError("Unknown value law")
        self.family=FAMILIES[index]
        self.pairs=pairs
        self.gains=np.asarray(gains,dtype=np.float32)
        self.packed=payload
        self.packed.flags.writeable=False
        at=HEADER.size
        self.order=None
        if self.family=="energy":
            self.order=payload[at:at+pairs]
            at+=pairs
        if self.family in ("direct_phase","zero"):
            if pairs!=0 or len(payload)!=at:
                raise ValueError("Unexpected coefficients")
            self.coeff=None
        else:
            self.coeff=PackedTable(payload[at:])
            width=basis(np.array([0]),self.family,pairs,self.order).shape[-1]
            if self.coeff.shape!=(width,HEADS,WIDTH):
                raise ValueError("Incompatible spectral dimensions")

    @property
    def nbytes(self):
        return self.packed.nbytes

    def __getitem__(self,rows):
        idx=np.asarray(np.arange(N)[rows])
        if self.family=="zero":
            return np.zeros((*idx.shape,HEADS,WIDTH),dtype=np.float32)
        if self.family=="direct_phase":
            # 4 head RMS scales only. Copy the polynomial rule's idea literally
            # into the output channels using a distinct polynomial per head.
            a,b = idx[...,None,None]%31,idx[...,None,None]//31
            k=np.arange(1,WIDTH+1)
            h=np.arange(1,HEADS+1)[:,None]
            phase=((a+h)*k+(b+h)*k*k+h*k**3)%131
            return (np.sqrt(2)*np.cos(2*np.pi*phase/131)*self.gains[:,None]).astype("f")
        symbols,inverse=np.unique(idx.reshape(-1),return_inverse=True)
        phi=basis(symbols,self.family,self.pairs,self.order)
        # Evaluate a small block of modes at a time. Avoid a resident expanded
        # coefficient matrix or dense cached token table. Use FP64 accumulation.
        out=np.zeros((len(symbols),HEADS*WIDTH),dtype=np.float64)
        for start in range(0,phi.shape[1],32):
            sl=slice(start,start+32)
            terms=self.coeff[sl].reshape(-1,HEADS*WIDTH)
            out+=phi[:,sl]@terms
        y=(out.reshape(len(symbols),HEADS,WIDTH)*self.gains[:,None]).astype("f")
        return y[inverse].reshape(*idx.shape,HEADS,WIDTH)


def build(family,pairs,gain,coeff=None,order=None):
    raw=HEADER.pack(MAGIC,FAMILIES.index(family),pairs,N,*gain)
    if order is not None:
        raw+=np.asarray(order,dtype=np.uint8).tobytes()
    if coeff is not None:
        raw+=coeff.packed.tobytes()
    return ValueLaw(np.frombuffer(raw,dtype=np.uint8))


def fit(table,family,pairs=0,bits=4,restore=True):
    """Project frozen values, optionally keep energetic frequencies, quantize.

    The only supervision is the Q5 table. No example labels or logits are used.
    """
    t=np.asarray(table,dtype=np.float64)
    if t.shape!=(N,HEADS,WIDTH) or not np.isfinite(t).all():
        raise ValueError("Expected finite 192 x 4 x 128 table")
    if family in ("direct_phase","zero"):
        return build(family,0,np.sqrt(np.mean(t**2,axis=(0,2))))
    order=None
    if family=="energy":
        z=np.fft.rfft(t,axis=0,norm="ortho")[1:-1]
        power=np.sum(abs(z)**2,axis=2)
        score=np.mean(power/np.maximum(power.sum(0),1e-14),axis=1)
        order=np.argsort(-score,kind="stable")[:pairs]
    phi=basis(np.arange(N),family,pairs,order)
    left=phi.T if family!="phase" else np.linalg.pinv(phi,rcond=1e-6)
    coeff=(left@t.reshape(N,-1)).reshape(-1,HEADS,WIDTH).astype("f")
    bitset=(bits,)*HEADS if isinstance(bits,int) else tuple(bits)
    coded=pack(coeff,bitset)
    gain=np.ones(HEADS)
    if restore:
        y=(phi@coded[:].reshape(len(coeff),-1)).reshape(t.shape)
        num=np.sum(t*t,axis=(0,2))
        den=np.sum(y*t,axis=(0,2))
        gain=np.clip(num/np.maximum(den,1e-12),.5,2.)
    return build(family,pairs,gain,coded,order)


def energy_report(table):
    full=np.fft.rfft(table,axis=0,norm="ortho")
    total=np.square(table).sum((0,2))
    power=2*(abs(full[1:-1])**2).sum(-1)
    return {str(k):(power[:k].sum(0)/total).tolist() for k in (8,16,32,48,64,80,88,92,95)}
