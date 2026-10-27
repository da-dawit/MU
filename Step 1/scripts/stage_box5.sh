#!/usr/bin/env bash
# On the Mac: gather what run_queue_mw_box5.sh needs into one folder (symlinks), laid out as on the box:
# results/box5/{minds,models,prior}. Box4's finished tests and minds are carried over. Prints what is missing.
#   bash "Step 1/scripts/stage_box5.sh" <stage dir>
set -u
cd "$(dirname "$0")/.."
ST=$1; B=results/box_mw; T=$ST/results/box5; mkdir -p $T/minds $T/models $T/prior
miss=0; ln_() { [ -e "$1" ] && ln -sf "$PWD/$1" "$2" || { echo "missing: $1"; miss=$((miss + 1)); }; }
for s in 0 1 2 3 4; do
  for k in L P S L45; do ln_ $B/mw_learned/minds/${k}_s$s.pkl $T/minds/${k}_s$s.pkl; done
  for k in P45 S45 H45; do ln_ $B/ml45_honest/minds/${k}_s$s.pkl $T/minds/${k}_s$s.pkl; done
  for k in L L45; do ln_ $B/mw_learned/models/${k}_s$s $T/models/${k}_s$s; done
  ln_ $B/ml45_honest/models/H45_s$s $T/models/H45_s$s
done
for s in 5 6 7 8 9; do
  for k in L P S; do ln_ $B/lives10/runs/minds/${k}_s$s.pkl $T/minds/${k}_s$s.pkl; done
  ln_ $B/lives10/runs/models/L_s$s $T/models/L_s$s
done
for d in box4 box5; do                                # tests finished before (both ways): not run again
  for f in $B/$d/dev/*_s*.txt $B/$d/ml45/*_s*.txt; do
    [ -e "$f" ] && grep -q "^== " "$f" && ln -sf "$PWD/$f" $T/prior/$(basename $f)
  done
  for f in $B/$d/minds/G*_s*.pkl $B/$d/minds/P_rel_s*.pkl; do   # minds built before (with their .ok): not built again
    [ -e "$f" ] && [ -e "${f%.pkl}.ok" ] && ln -sf "$PWD/$f" $T/minds/$(basename $f)
  done
done
echo "staged in $T: $(ls $T/minds | wc -l) minds, $(ls $T/models | wc -l) model folders, $(ls $T/prior | wc -l) earlier results; missing $miss"
