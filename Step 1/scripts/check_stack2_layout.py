"""Is stacking2's observation laid out as stack2_as_push assumes, and do its protocols load? (OBS 5.143; seconds)

  PYTHONPATH=. /venv/main/bin/python scripts/check_stack2_layout.py      (on the box; exit 0 = yes)

Expected: 84 numbers; blocks resting on the floor (z of 32:35 and 49:52 at half a block, 0.0325); the bottom goal on the
floor (66:69) and the top goal one block higher (77:80, 0.0975); CausalWorld's stacking2 protocol P0 resets.
"""
from __future__ import annotations

import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external.cw_client import CWPool, stack2_as_push, stack2_choose   # noqa: E402
import cw_pilot as P                                                         # noqa: E402


def main():
    pool = CWPool(2, {"task_generator_id": "stacking2"}, P.WORLD)
    try:
        O = pool.reset()
        z = O[0, [34, 51, 68, 79]] if O.shape[1] >= 80 else None
        print("obs size", O.shape[1], "| z of block 1, block 2, bottom goal, top goal:", None if z is None else np.round(z, 4))
        ok = O.shape[1] == 84 and z is not None and np.allclose(z, [0.0325, 0.0325, 0.0325, 0.0975], atol=0.006)
        O2 = pool.protocol("stacking2", ["P0", "P0"], [0, 1])
        V = stack2_as_push(O2, stack2_choose(O2))
        print("protocol P0 reset:", O2.shape, "-> seen as pushing:", V.shape, "| chosen blocks", stack2_choose(O2))
        ok = ok and O2.shape == (2, 84) and V.shape == (2, 56)
    finally:
        pool.close()
    print("LAYOUT OK" if ok else "LAYOUT WRONG")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
