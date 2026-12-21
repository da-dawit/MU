import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import whatif2 as W2
from whatif import chain
from load import tests
def chains_fixed(arm, task, prots):
    d = tests(arm, task); out = []
    for p in prots:
        s = d["prot"] == p
        if s.any():
            pp, v = chain(d, task, s)[:2]
            v = np.where(np.isnan(v), 0.0, v); v[-1] = v[-1] if v[-1] > 0 else 0.97
            out.append((pp, v))
    return out, chain(d, task, np.ones(len(d["last"]), bool))[2]
W2.chains = chains_fixed
import io, contextlib
