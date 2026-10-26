#!/usr/bin/env bash
# On the Mac: gather what run_queue_mw_box4.sh needs into one folder (symlinks), laid out as on the box:
# results/box4/{minds,models,prior}. Prints what is missing.
#   bash "Step 1/scripts/stage_box4.sh" <stage dir>
set -u
cd "$(dirname "$0")/.."
ST=$1; B=results/box_mw; T=$ST/results/box4; mkdir -p $T/minds $T/models $T/prior
miss=0; ln_() { [ -e "$1" ] && ln -sf "$PWD/$1" "$2" || { echo "missing: $1"; miss=$((miss + 1)); }; }
for s in 0 1 2 3 4; do
  for k in L P S L45; do ln_ $B/mw_learned/minds/${k}_s$s.pkl $T/minds/${k}_s$s.pkl; done
  for k in P45 S45 H45; do ln_ $B/ml45_honest/minds/${k}_s$s.pkl $T/minds/${k}_s$s.pkl; done
  for k in L L45; do ln_ $B/mw_learned/models/${k}_s$s $T/models/${k}_s$s; done
  ln_ $B/ml45_honest/models/H45_s$s $T/models/H45_s$s
  ln_ $B/mw_seeds/dev/base_s$s.txt $T/prior/base_s$s.txt
done
for s in 5 6 7 8 9; do
  for k in L P S; do ln_ $B/lives10/runs/minds/${k}_s$s.pkl $T/minds/${k}_s$s.pkl; done
  ln_ $B/lives10/runs/models/L_s$s $T/models/L_s$s
  ln_ $B/honest10/dev/base_s$s.txt $T/prior/base_s$s.txt
done
for s in 0 1 2 3 4 5 6; do ln_ $B/whole10/dev/PJ_act_s$s.txt $T/prior/PJ_act_s$s.txt; done
for f in $B/box4/dev/*.txt $B/box4/ml45/*.txt; do  # what an earlier box4 run finished (both ways), not run again
  [ -e "$f" ] && grep -q "^== " "$f" && ln -sf "$PWD/$f" $T/prior/$(basename $f)
done
for f in $B/box4/minds/G3_s*.pkl $B/box4/minds/G4_s*.pkl; do   # generations built before, not built again
  [ -e "$f" ] && ln -sf "$PWD/$f" $T/minds/$(basename $f)
done
echo "staged in $T: $(ls $T/minds | wc -l) minds, $(ls $T/models | wc -l) model folders, $(ls $T/prior | wc -l) earlier results; missing $miss"
