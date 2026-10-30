"""Checks MU_GRIP_MEMORY (OBS 5.256; cw_think.remember_light, start_depth), in seconds, without the simulator:
  python scripts/check_cw_memory.py
a. off (the default): a new grip starts at least at the floor a slip left, as before (start_depth without a memory);
b. the memory: a squeeze eased to d that held and moved the block is kept as the block's lightest working grip, only
   ever lowered, and lowers the slip's floor to it;
c. on: a new grip for that block starts no harder than its lightest working grip (and still at least the lowered floor);
   another block is untouched.
"""
import importlib
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def think(on):
    os.environ["MU_GRIP_MEMORY"] = "1" if on else "0"
    from step1.external import cw_think
    return importlib.reload(cw_think)


ok = True
TK = think(False)
a_ok = (TK.GRIP_MEMORY is False and TK.start_depth(0.015, (0, 0), {(0, 0): 0.022}, None) == 0.022
        and TK.start_depth(0.025, (0, 0), {(0, 0): 0.022}, None) == 0.025 and TK.start_depth(0.018, (0, 1), {}, None) == 0.018)
print(f"a. off by default: a new grip starts at least at the slip's floor, as before: {a_ok}"); ok &= a_ok
light, felt = {}, {(0, 0): 0.024}
TK.remember_light(light, felt, (0, 0), 0.017); TK.remember_light(light, felt, (0, 0), 0.019)
b_ok = light == {(0, 0): 0.017} and felt == {(0, 0): 0.017}
print(f"b. the lightest that held is kept and only lowered ({light}), and lowers the slip's floor ({felt}): {b_ok}"); ok &= b_ok
TK = think(True)
c_ok = (TK.GRIP_MEMORY is True and TK.start_depth(0.023, (0, 0), felt, light) == 0.017
        and TK.start_depth(0.015, (0, 0), {(0, 0): 0.014}, {(0, 0): 0.017}) == 0.015
        and TK.start_depth(0.023, (0, 1), felt, light) == 0.023)
print(f"c. on: a new grip starts no harder than the lightest that held (2.3 -> 1.7 cm), another block untouched: {c_ok}")
ok &= c_ok
think(False)
print("ALL PASS" if ok else "FAILED")
sys.exit(0 if ok else 1)
