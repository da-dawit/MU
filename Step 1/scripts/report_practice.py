"""Practice what fails (OBS 5.265, ADR-E81): how each life's practice went, round by round.

  python scripts/report_practice.py [results/box_f/cw5_practice]

Per task: each life's mastery (the share of a round's fresh worlds done, fractional success 0.9 or more; n fresh in
brackets) and its mean last fractional success over all the round's worlds (retries included), round by round; then
over lives: the first round's mastery against the last two rounds' (fresh worlds pooled), and how many lives mastered
the task (0.95 or more two rounds running) and when.
"""
import glob, json, os, sys


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "results/box_f/cw5_practice"
    runs = {}
    for f in sorted(glob.glob(os.path.join(root, "lives", "*", "practice.json"))):
        runs[os.path.basename(os.path.dirname(f))] = json.load(open(f))
    if not runs:
        print(f"(no practice.json under {root}/lives)"); return
    for task in ("picking", "pushing"):
        print(f"\n{task}: mastery on each round's fresh worlds (n fresh) | mean last fractional success, all worlds")
        first, late, mastered = [], [], []
        for life, r in runs.items():
            rows = [x for x in r["rounds"] if x["task"] == task]
            if not rows:
                print(f"   {life}: (not yet)"); continue
            line = "  ".join(f"r{x['round']} {x['mastery']:.2f} ({x['fresh']}) | {x['F_last']:.2f}" for x in rows)
            added = rows[-1]["memory"] - (rows[0]["memory"] - rows[0]["written"])
            print(f"   {life}: {line}   [{added} tries written]")
            done = lambda x: x["mastery"] * x["fresh"] if x["fresh"] else 0.0
            first.append((done(rows[0]), rows[0]["fresh"]))
            tail = rows[-2:] if len(rows) >= 2 else rows
            late.append((sum(done(x) for x in tail), sum(x["fresh"] for x in tail)))
            run2 = [i for i in range(1, len(rows)) if rows[i - 1]["mastery"] >= 0.95 and rows[i]["mastery"] >= 0.95]
            mastered.append(rows[run2[0]]["round"] if run2 else None)
        if first:
            f_ = sum(a for a, _ in first) / max(sum(n for _, n in first), 1)
            l_ = sum(a for a, _ in late) / max(sum(n for _, n in late), 1)
            got = [m for m in mastered if m is not None]
            print(f"   over lives: first round {f_:.2f} -> last two rounds {l_:.2f} (fresh worlds pooled); "
                  f"mastered by {len(got)} of {len(mastered)} lives" + (f" (rounds {sorted(got)})" if got else ""))


if __name__ == "__main__":
    main()
