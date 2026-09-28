"""Pre-box regression suite. Run before every GPU batch:  PYTHONPATH=. python scripts/regress.py [--run] [--arms a b]

1. STATIC (seconds): every key any arm sets in world/child/parent/dynasty must be a key the code READS.
   Six earlier failures were silent: an override that nothing read (OBS 5.21). World keys are already
   guarded by WorldConfig; child/parent/dynasty keys are checked here against the keys harvested from the
   source (acfg/pcfg/fam/care/shp/dcfg/gc/cc accesses) plus the yaml.
2. DYNAMIC (--run, minutes): every arm (or --arms) runs at tiny size and must finish and write its result.
"""
from __future__ import annotations

import argparse, json, re, subprocess, sys, time
from pathlib import Path
import yaml

HERE = Path(__file__).resolve().parent; STEP1 = HERE.parent
sys.path.insert(0, str(STEP1)); sys.path.insert(0, str(HERE))
from run_sweep import ARMS                                 # noqa: E402
from step1.config import WorldConfig, default_config_path  # noqa: E402


def harvested_keys() -> set:
    src = "".join(p.read_text() for p in (STEP1 / "step1").rglob("*.py"))
    keys = set(re.findall(r'(?:acfg|pcfg|fam|care|shp|dcfg|gc|cc|ac|md|pc|bm|raw\["child"\]|acfg\.get\("\w+", \{\}\))\s*(?:\.get\(|\[)\s*"(\w+)"', src))
    keys |= set(re.findall(r'\.get\("(\w+)"', src))              # nested dict reads such as acfg.get("social", {}).get("enabled")
    return keys


def leaves(d, prefix=""):
    for k, v in d.items():
        if isinstance(v, dict) and k not in ("schedule",):
            yield from leaves(v, f"{prefix}{k}.")
        else:
            yield f"{prefix}{k}", k


def static_check() -> list[str]:
    raw = yaml.safe_load(open(default_config_path()))
    known = harvested_keys()
    yaml_keys = set()
    for sec in ("child", "parent", "dynasty"):
        yaml_keys |= {k for _, k in leaves(raw[sec])}
    bad = []
    for arm, spec in ARMS.items():
        try:
            WorldConfig.from_yaml(default_config_path(), spec.get("world", {}))
        except Exception as e:
            bad.append(f"{arm}: world override rejected: {e}")
        for sec in ("child", "parent", "dynasty"):
            for path, k in leaves(spec.get(sec, {}) or {}):
                if k not in known and k not in yaml_keys:
                    bad.append(f"{arm}: {sec}.{path} is read by NO code (typo or dead key)")
        if spec.get("method") not in ("emergent", "telemetry", "random_parent", "vanilla", "family"):
            bad.append(f"{arm}: unknown method {spec.get('method')}")
    return bad


def dynamic(arms, out: Path) -> list[str]:
    bad = []
    py = sys.executable
    for arm in arms:
        t0 = time.time()
        cmd = [py, str(HERE / "run_sweep.py"), "--arms", arm, "--seeds", "0", "--envs", "16", "--gens", "2",
               "--updates", "12", "--trace-rollouts", "0", "--threads", "2", "--out", str(out)]
        r = subprocess.run(cmd, capture_output=True, text=True, env={**__import__("os").environ, "PYTHONPATH": str(STEP1),
                                                                        "WANDB_MODE": "disabled"})
        ok = r.returncode == 0 and "[done]" in r.stdout
        print(f"  {'ok ' if ok else 'FAIL'} {arm:22s} {time.time() - t0:5.0f}s")
        if not ok:
            bad.append(f"{arm}: " + (r.stderr.strip().splitlines() or ["no output"])[-1])
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--arms", nargs="*", default=None)
    ap.add_argument("--out", default="/tmp/igen_regress")
    a = ap.parse_args()
    s = static_check()
    print(f"STATIC: {len(ARMS)} arms checked, {len(s)} problems")
    for b in s:
        print("  ", b)
    d = dynamic(a.arms or list(ARMS), Path(a.out)) if a.run else []
    print(f"\nREGRESSION: {'PASS' if not s and not d else 'FAIL'}")
    for b in d:
        print("  ", b)
    sys.exit(0 if not s and not d else 1)


if __name__ == "__main__":
    main()
