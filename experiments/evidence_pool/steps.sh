#!/bin/bash
# Everything after the design was fixed, in order: the six final networks, the single scoring of the test windows, the further
# trainings, the ablations. A finished step is not repeated, so the script can be started again after an interruption.
#     DEVICE=cuda PYTHON=python bash steps.sh          (DEVICE=cpu: without a graphics card)
set -e; cd "$(dirname "$0")"; export PYTHONPATH=$PWD; P=${PYTHON:-python}; D=${DEVICE:-cuda}; mkdir -p runs results
J=runs/f_joint_s1,runs/f_joint_s2,runs/f_joint_s3
train() { if [ $D = cuda ]; then $P colab/remote_final.py --workers ${WORKERS:-6} --only $1; else $P cpu_final.py --only $1; fi; }
once() { local n=$1; shift; [ -f runs/$n.ok ] && return; echo "$(date -u +%H:%M:%S) $n"; "$@" > runs/$n.log 2>&1 && ! grep -q Traceback runs/$n.log && date > runs/$n.ok || { echo "$n FAILED"; tail -5 runs/$n.log; exit 1; }; }
have() { for r in "$@"; do [ -f runs/$r/model.pt ] || { echo "$r is missing, stopped"; exit 1; }; done; }
once final train f_
have f_{joint,plain}_s{1,2,3}
once score $P colab/remote_score.py --part main,atlas --device $D
once analysis $P analyze.py --scores results/test --out results/analysis.json
once lam $P lam.py --runs $J --out results/lam.npz --device $D
date > runs/main.done
[ -f dev_panels/dev_dwd_p.pt ] || rm -f runs/devpanel.ok                      # the windows are rebuilt on a new machine
once devpanel $P devpanel.py --out dev_panels
once further train o_,a_
have o_joint o_plain a_full a_plain a_lam0 a_global a_vote
[ -f results/ablate.json ] || once ablate $P ablate.py --runs a_full,a_vote,a_global,a_lam0,a_plain --out results/ablate.json --device $D --chunk $([ $D = cuda ] && echo 96 || echo 16)
once score_curve $P colab/remote_score.py --part curve,floor --device $D
once extra $P extra.py --results results --out results/extra.json
# added after the scoring (PROTOCOL.md, 25 December 2026, 13:48 and 13:53): two numerical checks, and three comparisons on development windows
have o_joint_lam0
once exact $P exact_crps.py --runs $J --out results/exact --device $D
once precision $P check_precision.py --runs $J --out results/precision.json
once complete_one $P complete.py --joint runs/o_joint --plain runs/o_plain --also nolik=runs/o_joint_lam0 --out results/complete_one.json --device $D
once complete_any $P complete.py --joint runs/a_full --plain runs/a_plain --also nolik=runs/a_lam0 --out results/complete_any.json --device $D
# the runs on unseen failures once more with the seeds 2 and 3 and with 10,000 steps (PROTOCOL.md, 25 December 2026, 14:21)
once repetitions train r_
have r_{joint,plain,lam0}_s{2,3} r_{joint,plain}_long
for s in 2 3; do once complete_s$s $P complete.py --joint runs/r_joint_s$s --plain runs/r_plain_s$s --also nolik=runs/r_lam0_s$s --out results/complete_s$s.json --device $D; done
once complete_long $P complete.py --joint runs/r_joint_long --plain runs/r_plain_long --out results/complete_long.json --device $D
once complete_mean $P complete.py --joint runs/o_joint,runs/r_joint_s2,runs/r_joint_s3 --plain runs/o_plain,runs/r_plain_s2,runs/r_plain_s3 --also nolik=runs/o_joint_lam0+runs/r_lam0_s2+runs/r_lam0_s3 --out results/complete_mean.json --device $D
once quantiles $P check_quantiles.py --run runs/a_full --out results/quantiles.json
once repeats $P repeats.py --scores results/test --out results/repeats.json
once check $P check_results.py --results results --out results/check.json
date > runs/after.done; echo "all steps finished"
