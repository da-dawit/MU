"""The parent teaches an already practised mind what "done" feels like (mw_done, OBS 5.180):
  ~/.venvs/igen_mw/bin/python scripts/teach_done_mw.py --mind <practised.pkl> --out <with_done.pkl> [--episodes 2]

The child practises each of the 35 dev-train tasks (never a development-split or test task) a few more episodes, with
the parent there to say "done!" when Meta-World's success is met. Only what "done" felt like is kept: the mind's
memory, gut and sense of success are saved as they were, so the effect of knowing when it is done is measured alone.
"""
import argparse, copy, os, pickle, sys, time, warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mind", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--seed", type=int, default=5000)
    ap.add_argument("--train", default="dev", choices=["dev", "all"])
    a = ap.parse_args()
    import metaworld.env_dict as ED
    from dev_eval_mw import DEV_TEST
    from step1.external import mw_mind as MM
    t = pickle.load(open(a.mind, "rb")); mem, gut, fs = t[:3]
    extra = t[3] if len(t) > 3 else {}
    extra = dict(extra) if isinstance(extra, dict) else {"done": extra}      # (what else the mind has, kept)
    tasks = [t for t in ED.ML45_V3["train"] if a.train == "all" or t not in DEV_TEST]
    child = MM.MWMind(copy.deepcopy(mem), copy.deepcopy(gut), felt_success=fs)
    t0 = time.time(); steps = MM.practice(child, tasks, seed=a.seed, episodes=a.episodes, naming=True)
    d = child.done; n = len(d.gut.v); pos = sum(v > 0 for v in d.gut.v)
    extra["done"] = d
    pickle.dump((mem, gut, fs, extra), open(a.out, "wb"))
    print(f"taught in {len(tasks)} tasks, {steps} steps ({time.time() - t0:.0f} s): {pos} moments named done, "
          f"{n - pos} not; saved {a.out}", flush=True)


if __name__ == "__main__":
    main()
