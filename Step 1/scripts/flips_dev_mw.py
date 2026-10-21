"""Which goals flipped between two development-split results from dev_eval_mw.py, and how MU's belief changed (OBS 5.172):
  ~/.venvs/igen_mw/bin/python scripts/flips_dev_mw.py results/mw_mind/A.txt results/mw_mind/B.txt

For every (task, goal) whose evaluation successes differ: A's and B's successes (of 3), what each believed the goal was
about and how far the belief was from the true goal, and the best reward felt in adaptation when recorded (10: MU felt
success). Then a summary: goals won and lost, and how many of each had the belief move by more than 2 cm.
"""
import ast, re, sys


def load(p):
    d = {}
    for line in open(p):
        m = re.match(r"\s+(\S+)\s+evaluation \d+/\d+; per goal (\d+); believed \([^)]*\): (.*)$", line)
        if m:
            d[m.group(1)] = (m.group(2), ast.literal_eval(m.group(3)))
    return d


def main():
    a, b = load(sys.argv[1]), load(sys.argv[2])
    won = lost = moved_won = moved_lost = 0
    for t in sorted(a):
        if t not in b:
            continue
        (pa, ba), (pb, bb) = a[t], b[t]
        rows = []
        for g in range(min(len(pa), len(pb))):
            if pa[g] == pb[g]:
                continue
            ea, eb = ba[g][1], bb[g][1]
            moved = ba[g][0] != bb[g][0] or abs(ea - eb) > 0.02
            felt = lambda x: f", felt {x[2]}" if len(x) > 2 else ""
            rows.append(f"g{g} {pa[g]}->{pb[g]} (belief {ba[g][0]}@{ea:.3f}{felt(ba[g])} -> {bb[g][0]}@{eb:.3f}{felt(bb[g])})")
            if int(pb[g]) > int(pa[g]):
                won += 1; moved_won += moved
            else:
                lost += 1; moved_lost += moved
        if rows:
            print(f"{t}:\n    " + "\n    ".join(rows))
    print(f"\ngoals won {won} (belief moved in {moved_won}), lost {lost} (belief moved in {moved_lost})")


if __name__ == "__main__":
    main()
