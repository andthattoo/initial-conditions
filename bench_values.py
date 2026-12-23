"""Measure CPU synthesis for the same row requests, excluding file I/O and Qwen."""
import os
if __name__=="__main__":
    os.environ["OPENBLAS_NUM_THREADS"]="1"
    os.environ["MKL_NUM_THREADS"]="1"
    os.environ["OMP_NUM_THREADS"]="1"
import json
from pathlib import Path
import platform
import timeit

import numpy as np
from phase_memory import Memory


def bench(table,rows,loops,repeats):
    fetch=lambda:table[rows]
    for _ in range(5):
        fetch()
    times=timeit.repeat(fetch,number=loops,repeat=repeats)
    return float(np.median(times)*1e6/loops)


def main():
    out=Path("results/qwen3_05")
    files={"stored":out.parent/"qwen3_04/poly31.npz"}
    files.update({p.stem:p for p in sorted(out.rglob("*.npz"))})
    loops,repeats=30,7
    rows=np.random.default_rng(5501).permutation(192)
    report=dict(method="Median microseconds per NumPy call. Distinct indices. Five warmups.",
                loops=loops,repeats=repeats,numpy=np.__version__,python=platform.python_version(),
                processor=platform.processor(),platform=platform.system(),data={})
    for name,file in files.items():
        m=Memory.load(file)
        stats={str(n):bench(m.table,rows[:n],loops,repeats) for n in (1,32,192)}
        report["data"][name]=stats
        print(name, *(round(x,1) for x in stats.values()))
    (out/"latency.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
