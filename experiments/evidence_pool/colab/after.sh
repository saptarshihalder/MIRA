#!/bin/bash
# Everything that follows the six final networks, one step after the other so that the memory of the GPU suffices:
# the single scoring of the test windows, the seven further trainings with the ablations, the failure curves, the timing.
J=runs/f_joint_s1,runs/f_joint_s2,runs/f_joint_s3; F=runs/f_plain_s1,runs/f_plain_s2,runs/f_plain_s3
for r in ${J//,/ } ${F//,/ }; do until [ -f $r/model.pt ]; do sleep 5; done; done
sleep 5
python colab/remote_score.py --part main,atlas > runs/score.log 2>&1
python analyze.py --scores results/test --out results/analysis.json > runs/analysis.log 2>&1
python lam.py --runs $J --out results/lam.npz --device cuda > runs/lam.log 2>&1
python timing.py --joint $J --plain $F --out results/timing_gpu.json --device cuda --job > runs/timing.log 2>&1
date > runs/main.done
python devpanel.py --out dev_panels > runs/devpanel.log 2>&1                      # the ablations are scored on these windows
python colab/remote_final.py --workers 5 --only o_,a_ > runs/final.log 2>&1
python colab/remote_score.py --part curve,floor > runs/score_curve.log 2>&1
python extra.py --results results --out results/extra.json > runs/extra.log 2>&1
date > runs/after.done
