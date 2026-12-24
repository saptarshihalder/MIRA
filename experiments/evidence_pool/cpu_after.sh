#!/bin/bash
# colab/after.sh on a processor: the single scoring of the test windows, the further trainings, the ablations. PYTHON names the interpreter.
# Every step ends the script when it fails, and a finished step is not repeated.
set -e; cd "$(dirname "$0")"; export PYTHONPATH=$PWD; P=${PYTHON:-python}; mkdir -p runs results
J=runs/f_joint_s1,runs/f_joint_s2,runs/f_joint_s3
once() { local n=$1; shift; [ -f runs/$n.ok ] || { "$@" > runs/$n.log 2>&1; ! grep -q Traceback runs/$n.log; date > runs/$n.ok; }; }
for r in runs/f_{joint,plain}_s{1,2,3}; do [ -f $r/model.pt ] || { echo "$r is missing"; exit 1; }; done
once score $P colab/remote_score.py --part main,atlas --device cpu
once analysis $P analyze.py --scores results/test --out results/analysis.json
once lam $P lam.py --runs $J --out results/lam.npz
once further $P cpu_final.py --only o_,a_
for r in runs/{o_joint,o_plain,a_full,a_plain,a_lam0,a_global,a_vote}; do [ -f $r/model.pt ] || { echo "$r is missing"; exit 1; }; done
once devpanel $P devpanel.py --out dev_panels
once ablate $P ablate.py --runs a_full,a_vote,a_global,a_lam0,a_plain --out results/ablate.json --chunk 16
once score_curve $P colab/remote_score.py --part curve,floor --device cpu
once extra $P extra.py --results results --out results/extra.json
