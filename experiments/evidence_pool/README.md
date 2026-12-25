# Universal Pool Transformer: one joint density for every pattern of sensor failures

| File | Purpose |
|---|---|
| `joint.py` | the network that writes the density (`JointNet`), exact conditioning (`predictive`), scores |
| `plain.py` | the matched transformer (one free answer per query) |
| `data.py` | source windows, closed-form Gaussian model, reporting steps, scoring panels |
| `train.py` | training; `colab/remote_final.py` lists the exact commands of all networks of the paper |
| `evaluate.py`, `colab/remote_score.py` | scores on the test windows |
| `analyze.py`, `extra.py`, `ablate.py`, `lam.py`, `timing.py`, `atlas.py` | statistics, further analyses, ablations, constant of the known inequality without a hidden state, computing time, forecast of failure costs |
| `check_results.py` | second computation of the nine primary comparisons and of all results on unseen failures without the functions of `analyze.py`, $P$ values and tests that do not assume a normal distribution |
| `exact_crps.py`, `check_precision.py` | numerical checks added after the scoring: CRPS with all components of the pool, single against double precision |
| `repeats.py` | where UPT loses against the matched transformer: repeated and new target values (added after the scoring) |
| `complete.py` | added after the scoring, development windows only: the matched transformer completed by the density of UPT, UPT trained without the likelihood of the readings, and the repetitions with other seeds and with longer training |
| `check_quantiles.py` | added after the scoring, development windows only: the CRPS from 100 quantiles, as computed for TabPFN-3.5, against the closed form |
| `theory/` | numerical checks of the theorems (`check_hidden.py`: Theorem 3) and the two experiments with a known law |
| `PROTOCOL.md` | the plan with its dated amendments |
| `devpanel.py`, `devscore.py`, `devcomb.py` | development windows (before 10 September 2026) used to choose the design |

`steps.sh` runs everything in order and continues after an interruption (`modal_run.py`: on a graphics card of Modal;
`cpu_final.py`: training without a graphics card). The order: `colab/remote_final.py` (training), `colab/remote_score.py` (scores),
`analyze.py`, `lam.py`, the ablations, `extra.py`, `exact_crps.py`, `check_precision.py`, `complete.py`, `check_quantiles.py`, `repeats.py`, `timing.py`,
`check_results.py`, then `paper/scientific_reports/tools/make_results.py`.

`results/` holds the scores of every test window, from which all numbers, tables and figures of the paper are computed. `scratch/`
holds old versions of scripts and tests; nothing in it belongs to the results.
