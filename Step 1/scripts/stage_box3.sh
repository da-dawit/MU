#!/usr/bin/env bash
# On the Mac: gather what run_queue_mw_box3.sh needs into one folder (symlinks), laid out as on the box:
# results/box3/{minds,models,prior}. Prints what is missing.
#   bash "Step 1/scripts/stage_box3.sh" <stage dir>
set -u
cd "$(dirname "$0")/.."
ST=$1; B=results/box_mw; T=$ST/results/box3; mkdir -p $T/minds $T/models $T/prior
miss=0; ln_() { [ -e "$1" ] && ln -sf "$PWD/$1" "$2" || { echo "missing: $1"; miss=$((miss + 1)); }; }
for s in 0 1 2 3 4; do
  for k in L P S L45; do ln_ $B/mw_learned/minds/${k}_s$s.pkl $T/minds/${k}_s$s.pkl; done
  for k in P45 S45; do ln_ $B/ml45_honest/minds/${k}_s$s.pkl $T/minds/${k}_s$s.pkl; done
  for k in L L45; do ln_ $B/mw_learned/models/${k}_s$s $T/models/${k}_s$s; done
  ln_ $B/mw_seeds/dev/base_s$s.txt $T/prior/base_s$s.txt
  ln_ $B/mw_fix/minds/L2_s$s.pkl $T/minds/L2_s$s.pkl; ln_ $B/mw_fix/models/L2_s$s $T/models/L2_s$s
  ln_ $B/mw_fix/act/L2_act_s$s.txt $T/prior/L2_act_s$s.txt
done
for s in 5 6 7 8 9; do
  for k in L P S; do ln_ $B/lives10/runs/minds/${k}_s$s.pkl $T/minds/${k}_s$s.pkl; done
  ln_ $B/lives10/runs/models/L_s$s $T/models/L_s$s
  ln_ $B/honest10/dev/base_s$s.txt $T/prior/base_s$s.txt
  ln_ $B/lives10/runs/minds/L2_s$s.pkl $T/minds/L2_s$s.pkl; ln_ $B/lives10/runs/models/L2_s$s $T/models/L2_s$s
  ln_ $B/lives10/runs/dev/L2_act_s$s.txt $T/prior/L2_act_s$s.txt
done
for s in 0 1 2 3 4 5 6; do ln_ $B/whole10/dev/PJ_act_s$s.txt $T/prior/PJ_act_s$s.txt; done
for s in 0 1 2 3 4 5 6 7 8 9; do ln_ $B/lives10/all/P_act_s$s.txt $T/prior/P_act_s$s.txt; done
for f in $B/box3/devkeep/*.txt; do                 # what the stopped run (OBS 5.211) finished, not run again
  case $(basename $f) in L2A_act_*|PJA_act_*) continue;; esac
  [ -e $T/prior/$(basename $f) ] || ln -sf "$PWD/$f" $T/prior/$(basename $f)
done
echo "staged in $T: $(ls $T/minds | wc -l) minds, $(ls $T/models | wc -l) model folders, $(ls $T/prior | wc -l) earlier results; missing $miss"
