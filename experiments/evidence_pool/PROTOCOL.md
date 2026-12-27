# Protocol of the evidence-gated joint network (Scientific Reports version)

Written on 24 December 2026, before any of the networks below was scored on a test window. This file is not
registered anywhere and was not under version control when it was written; it records the order of the work, nothing more.

## What was known before

* The 2,344 test windows (7 networks, 10 September to 12 October 2026) and the outputs of TabPFN-3.5 on them were built
  in October 2026 for protocols v16 and v17 of the earlier model (`experiments/lifted_cavity`). Their results are known:
  on these windows the earlier model lost to TabPFN-3.5 on river gauges and helped it by 0.02 to 0.03 nats when attached.
* The windows are therefore not untouched by the project, only by the present networks.
* All design choices of the present network were made on the last quarter of the source periods
  (`train.py --split train`, 40 windows per network, seed 777). Runs: d1 (three kinds of worlds, log loss only),
  d2 (CRPS term added; pointer added to the matched transformer), d3 (value worlds added).

Development scores (mean over the seven networks, standardized targets; 0 / 3 / 6 further sensors removed):

| run | steps | log loss | squared error | CRPS |
|---|---|---|---|---|
| d1 joint | 1,200 | -2.101 / -2.090 / -2.018 | .177 / .195 / .224 | |
| d2 joint | 400 of 800 | -2.015 / -2.002 / -1.933 | .179 / .194 / .223 | .164 / .173 / .191 |
| d2 matched transformer | 400 of 800 | -2.089 / -2.041 / -1.953 | .216 / .232 / .253 | .188 / .197 / .212 |
| d3 joint | 400 of 800 | -2.193 / -2.143 / -2.027 | .189 / .211 / .239 | .170 / .182 / .203 |
| d3 joint | 800 | -2.211 / -2.169 / -2.059 | .183 / .206 / .235 | .167 / .180 / .200 |

Value worlds lower the log loss by about 0.1 to 0.2 nats and raise CRPS and squared error slightly. They are kept,
because the log loss is the primary score. This trade is a known property of the design and will be stated.

## Frozen design

`joint.py` and `plain.py` with their default arguments; `train.py --split full --steps 2000` with all other arguments at
their defaults. Test targets of each network are never training targets (`data.raw`).

| name | arguments | seeds |
|---|---|---|
| f_joint | --model joint --drop any | 1, 2, 3 |
| f_plain | --model plain --drop any | 1, 2, 3 |
| o_joint | --model joint --drop one | 1, 2 |
| o_plain | --model plain --drop one | 1, 2 |
| o_joint_lam0 | --model joint --drop one --lam 0 | 1 |
| a_novalue, a_norepeat, a_nolocal, a_noglobal | --model joint --drop any with one kind of worlds removed | 1 |

A run that diverges is repeated once with seed + 10 and reported. No other run is added after scoring.

## Scoring (once)

* UPT = equal-weight pool of the densities of f_joint 1-3; matched transformer = equal-weight pool of f_plain 1-3.
* Conditions: all available sensors, and the stored masks with 3 and 6 further sensors removed (shared with TabPFN-3.5).
* Unit: mean over the 48 queries of a window; paired differences; mean within each of the 49 groups (network and test
  period); mean over groups; t interval with 48 degrees of freedom.
* The 17 windows on which TabPFN-3.5 is undefined (constant calibration targets) are left out of all comparisons with it.

Primary comparisons (log loss, Bonferroni, 99.17% intervals, joint level 95%), all against TabPFN-3.5:

1. UPT alone with 0, 3 and 6 removed sensors.
2. UPT combined with TabPFN-3.5 with 0, 3 and 6 removed sensors. Weight per window and condition from the 4-fold
   cross-fit of the calibration rows (rule P3 of protocol v15, unchanged: `pool_eval15.stack_weight`, grid G1).

An endpoint is met when its interval excludes zero. All six are reported whatever they show.

Secondary (95%, descriptive): UPT against the matched transformer, the closed-form Gaussian and Bayesian regression; CRPS,
RMSE and coverage for all methods; per-network results; the combination of the matched transformer with TabPFN-3.5.

Further planned analyses:

* Unseen failures: o_joint and o_plain (trained with at most one removed sensor) and f_joint and f_plain scored with
  0 to 10 removed sensors, nested random order (`evaluate.py --curve`), mean of the single networks. o_joint_lam0 shows
  the role of the likelihood of the readings.
* Forecast of failure cost (`forecast.py`): for each window the cost of losing a set of sensors is computed from the
  written density before any query is seen, and compared with the realized increase of the log loss.
* Ablations: f_joint seed 1 against the four a_* runs.
* Sensitivity to the smallest target noise: floors 3e-4 and 3e-3 instead of 1e-3 calibration standard deviations.
* Time per window and per query on the laptop processor.

---

# Addendum of 24 December 2026, 22:40 (IST): new design, new training, new endpoints

Written before any network of this folder was scored on a test window. It replaces "Frozen design", the run list and the
endpoints above. The text above is left as it was.

## Why the first frozen design was given up

The first design (d3: 163,250 weights) was compared with the stored outputs of TabPFN-3.5 on *development windows*: the
windows of protocols v13 and v15 (four networks, April or July to 9 September 2026) that end before the test period, rebuilt
by `devpanel.py` (largest relative error of the stored squared errors: 0). Their targets are never test targets, and the
networks compared on them were trained with `--dev`, which also keeps these targets out of training. Findings:

1. The log density at the target was far better than that of TabPFN-3.5 (+0.96 nats with all sensors), but the CRPS was 25 to
   28% *worse* on river gauges. River flow is reported in steps (0.01 ft3/s below 10 ft3/s, three significant digits above)
   and stays constant for hours. A density that puts very narrow peaks on values seen before earns a high log density
   without forecasting better.
2. The networks are therefore trained on the probability of the reporting step that holds the target (`--cell 1`,
   `data.step`, `joint.mix_logcell`) instead of the density at the target. This alone lowered the CRPS on rivers by 7 to 13%.
3. The stored outputs of TabPFN-3.5 hold its density at the target, its mean, its CRPS, its squared error and its coverage,
   but not the probability of a reporting step. That probability is approximated by density times step, at most 1. The
   approximation favours TabPFN-3.5 when its peak is narrower than the step.
4. CRPS is not affected by rounding in this way and is exact for both models. It becomes the main score.

## Development scores (every second development window, 2,181 windows, 92 groups, networks trained for 3,000 steps)

Ratio of the CRPS to that of TabPFN-3.5 (below 1: better), New York / Washington / air pressure / PM2.5:

| run | weights | 0 lost | 6 lost |
|---|---|---|---|
| d3_density: first design, density at the target | 163,250 | 1.277 / 1.255 / .899 / .985 | 1.318 / 1.263 / .841 / .991 |
| d3_cell: + reporting step | 163,250 | 1.190 / 1.153 / .873 / .985 | 1.153 / 1.129 / .783 / .985 |
| p3_cell: + paths between rows (slide 3) | 180,278 | 1.174 / 1.155 / .877 / .988 | 1.123 / 1.112 / .782 / .986 |
| p3b_cell: + distance-biased attention | 180,338 | 1.190 / 1.149 / .879 / .989 | 1.130 / 1.118 / .784 / .986 |
| p3s_cell: p3_cell + three sizes per world | 181,829 | 1.171 / 1.150 / .872 / .987 | 1.111 / 1.098 / .779 / .984 |
| p3sb_cell: both | 181,889 | 1.166 / 1.144 / .874 / .988 | 1.112 / 1.105 / .780 / .985 |
| p3w_cell: p3_cell, width 128, 4 blocks | 902,326 | 1.148 / 1.131 / .871 / .981 | 1.110 / 1.103 / .780 / .982 |
| **p3sbw_cell: all of it** | 905,493 | 1.155 / 1.125 / .868 / .980 | 1.100 / 1.096 / .776 / .981 |
| plain_cell: first matched transformer, reporting step | 173,469 | 1.294 / 1.350 / .961 / 1.011 | 1.327 / 1.295 / .872 / 1.005 |

On these windows the final design is worse than TabPFN-3.5 on rivers and better on air pressure and PM2.5. This was known
before the test windows were scored.

Combination with TabPFN-3.5 (`devcomb.py`, weight from the stored 4-fold cross-fit of the calibration rows, scored at the
reporting step), p3w_cell: +0.107 [+0.089, +0.125], +0.106 [+0.088, +0.125], +0.135 [+0.109, +0.160] nats with 0, 3 and 6
sensors lost. The weight with the highest cross-fit likelihood ("best") and its posterior mean ("mean") gave the same gain;
"best" is used because it is the rule of protocol v15.

## Final design and runs

`joint.py`: `d=128, layers=4, ff=256, slide=3, sizes=True, pair=True` (905,493 weights). `plain.py`: `d=128, layers=4, ff=256,
near=True, pair=True` (881,133 weights); the matched transformer receives the same local statistics and the same distance-biased
attention. Both: `train.py --split full --batch 64 --queries 24 --micro 1 --per-net 600 --reuse 3 --cell 1`, all other
arguments at their defaults, one GPU of Google Colab (`colab/remote_final.py` holds the exact commands). The f runs take 10,000
steps, the o runs 5,000. No `--dev`: the development targets return to the training set. (A first start of the f runs was lost
with its machine before it was read or scored; the same commands were started again.)

| name | arguments | seeds |
|---|---|---|
| f_joint | --model joint --drop any | 1, 2, 3 |
| f_plain | --model plain --drop any | 1, 2, 3 |
| o_joint | --model joint --drop one | 1, 2 |
| o_plain | --model plain --drop one | 1, 2 |
| o_joint_lam0 | --model joint --drop one --lam 0 | 1 |

Ablations are made on the development windows only (3,000 steps, seed 1, `--dev`): the final design without paths, without
sizes, without repeat and value worlds, without local worlds, without distance bias, with the density instead of the reporting
step, without the likelihood of the readings, and the final matched transformer. The full design is trained once more with the
same budget (a_full), and `ablate.py` compares every variant with it, paired by window.

A run that diverges is repeated once with seed + 10 and reported. No other run is added after scoring.

Added on 25 December 2026, 00:25 (IST), before any test window was scored: two further ablations on the development windows with
the same budget. `a_global` keeps only the two global worlds. `a_vote` keeps one world without shared factors, that is, one
Gaussian vote per sensor about the target (the class of Theorem 1), written by the same transformer.

Changed on 25 December 2026, 01:05 (IST), before any test window was scored and before any o or a run was started: the list of
further runs is shortened to save computing time. o_joint and o_plain (at most one lost sensor) are trained once, with the same
budget as the ablations (3,000 steps, seed 1, `--dev`), and are compared with a_full and a_plain, which differ from them only in
the number of lost sensors in training. The ablations are a_vote, a_global, a_lam0 and a_plain against a_full. The other variants
listed above (without paths, sizes, repeat and value worlds, local worlds or distance bias, density instead of reporting step) and
o_joint_lam0 are not run. The six final networks, the nine primary comparisons and the scoring do not change.

Added on 25 December 2026, 01:08 (IST), before any test window was scored to the knowledge of the project: the connection to the Colab machine
that trained the six final networks was lost during training, and none of its networks or scores has been read. The same six
commands are started again on a processor (`cpu_final.py`); only the device and the interval between checkpoints differ. If the
networks of the Colab machine are recovered complete, they are the final networks, because they were started first, and the
networks trained here are discarded without being scored. Otherwise the networks trained here are the final networks. The choice
does not depend on any score.

Correction: the entry above stamped 01:05 (IST) was already in the file at 01:01 (IST), so its stamp is a few minutes late.

Added on 25 December 2026, 01:21 (IST), before any test window was scored: if the networks trained on a processor are used, the scoring and the
ablations also run on a processor (`cpu_after.sh`). The CRPS keeps the 512 heaviest components used on a graphics card (`--top 512`),
so the scores are defined as before. The steps were tried with untrained networks on development windows only.

Added on 25 December 2026, 12:22 (IST), before any test window was scored: the training on a processor stood still from 03:12 to 12:16 (IST)
because its machine was shut down. f_joint_s1 continues from its checkpoint at step 2,400 and f_plain_s1 from step 1,800, as
`train.py` does after every interruption. The six commands of `colab/remote_final.py` may also be run, unchanged and from the start,
on a graphics card of Modal (`modal_run.py`). The final networks are the first complete set in the order Colab, Modal, processor at
the moment the scoring starts; the other sets are discarded without being scored, and the choice is not changed afterwards.
`steps.sh` replaces `cpu_after.sh`; the steps are the same.

Added on 25 December 2026, 12:47 (IST), before any test window was scored: the six commands of `colab/remote_final.py` were started
from the beginning on one H100 graphics card of Modal at 12:43 (IST) (`modal_run.py`). The card was chosen by the time per training
step (`colab/bench.py`), not by any score. The scoring and the ablations follow on the same card without a further decision.

Added on 25 December 2026, 13:22 (IST), while the test windows are being scored and before any score was looked at: all six networks
of Modal finished without divergence (10,000 steps in 34 minutes each), and their scoring started at 13:18 (IST). They are the final
networks. The training on the processor (f_joint_s1 at step 3,600, f_plain_s1 at step 2,700) was stopped, and its networks were
deleted without being scored.

Added on 25 December 2026, 13:48 (IST), after the nine primary comparisons were known (UPT has a higher CRPS than the matched
transformer) and before the scores of the unseen failures on the test windows were read:

* `exact_crps.py`: the CRPS of UPT on the test windows with all 2,631 components instead of the 512 heaviest. A numerical check of
  the declared scores, which stay as they are.
* `complete.py`: the *completion* of the matched transformer, that is, its answers to complete readings averaged over the lost
  readings under the density of UPT. By Theorem 2 this is again one joint density. It is evaluated on the development windows only
  (every second window, 0 to 10 lost sensors, 16 samples, no other setting is tried), with the networks a_full and a_plain and with
  o_joint and o_plain. A first look with 8 samples on 92 development windows preceded this entry. The test windows are not used,
  because the idea came after their primary scores were known.

Added on 25 December 2026, 13:53 (IST), after all scores had been read:

* `o_joint_lam0` (at most one lost sensor in training, no likelihood of the readings), which was planned at first and dropped at
  01:05 to save time, is trained after all with the budget of the other further runs (3,000 steps, seed 1, `--dev`). Reason: the
  ablation a_lam0 shows no effect of this term, but its training contains up to eight lost sensors, whereas Theorem 3 says that the
  term protects against failures that the training did not contain. The run is compared with o_joint on the development windows
  only (`complete.py --also`), for 0 to 10 lost sensors, and is reported whatever it shows. The rule that no run is added after the
  scoring stays in force for the test windows.
* `atlas.py`: for 2 of the 392 windows the forecast of the costs was undefined, because one of the 48 samples of the target from the
  written density lay below zero concentration, where the reporting step was not defined. Such samples now get the reporting step
  of zero, and all forecasts are computed again with the same random numbers. The realized costs do not depend on this. They are
  now also stored for each half of the queries, which shows how well a cost can be measured on 24 queries at all.

Correction, 25 December 2026, 14:05 (IST): the two undefined forecasts did not come from samples below zero, but from the other end.
In each of the two windows one sample of the broad share was a concentration above 10^15, where a reporting step of 0.1 is zero in
double precision, so the loss was infinite under every pattern. The width of the step cancels in a cost, and `atlas.py` now keeps it
finite. The two air-quality networks are computed once more; the others have no such sample. The step for samples below zero stays as
changed above; it altered the costs of 8 windows by at most 0.001 nats. The second run gave the same realized costs as the first
(largest difference 1e-6).

Added on 25 December 2026, 14:21 (IST), after all scores had been read and before any of these runs was started: the results on unseen
failures rest on one training run per network. They are repeated on the development windows only (`colab/remote_final.py --only r_`,
then `complete.py`), and all of them are reported whatever they show.

* `r_joint_s2`, `r_joint_s3`, `r_plain_s2`, `r_plain_s3`, `r_lam0_s2`, `r_lam0_s3`: o_joint, o_plain and o_joint_lam0 with the
  training seeds 2 and 3 and nothing else changed (3,000 steps, at most one lost sensor, `--dev`). Each seed is scored as seed 1 was,
  with 0 to 10 lost sensors, and the averages of the three networks are scored as well.
* `r_joint_long`, `r_plain_long`: o_joint and o_plain (seed 1) with 10,000 steps, the length of the final networks.

No network of this list is scored on a test window, and the comparisons on the test windows stay as they are.

Added on 25 December 2026, 14:46 (IST), after the score of seed 2 had been read:

* `complete.py` could average several networks for UPT and for the matched transformer, but not for UPT without the likelihood of the
  readings. The first scoring of the averages (results/complete_mean) therefore lacks this comparison, which the entry of 14:21
  announced. `--also name=run+run+run` now averages, and the averages are scored again with the same random numbers; the other values
  must not change.
* `check_quantiles.py`: the CRPS of TabPFN-3.5 was computed from 100 quantiles of its prediction, that of the networks in closed form.
  The check applies both formulas to the same predictions of a_full on every 50th development window, with 0 and 6 lost sensors.

## Scoring (once)

UPT = equal-weight pool of f_joint 1-3; matched transformer = equal-weight pool of f_plain 1-3. Conditions, masks, windows,
the 49 groups and the 17 windows on which TabPFN-3.5 is undefined are as above.

*CRPS ratio.* The CRPS of a window is its mean over the 48 queries, divided by the standard deviation of the target in the
calibration table, so that every window counts alike whatever the size of its river. For every group the logarithm of the ratio
of the mean CRPS of two methods is computed; the mean over the 49 groups gets a t interval with 48 degrees of freedom.

*Log loss at the reporting step.* Minus the logarithm of the probability of the reporting step that holds the target; for
TabPFN-3.5 the approximation of finding 3. Paired differences, mean within groups, t interval over groups.

Primary comparisons (nine, Bonferroni: 99.44% intervals, joint level 95%), each with 0, 3 and 6 lost sensors:

1. CRPS ratio of UPT to the matched transformer.
2. CRPS ratio of UPT to TabPFN-3.5.
3. Log loss at the reporting step of UPT combined with TabPFN-3.5 against TabPFN-3.5 alone (rule "best").

All nine are reported whatever they show.

Secondary (95%, descriptive): the same scores for all other pairs of methods, RMSE, log density, coverage, results per network,
the combination of the matched transformer with TabPFN-3.5. Further analyses as planned above: unseen failures (`--curve`),
forecasts of failure cost for all 2,048 patterns (`atlas.py`, which replaces `forecast.py`), noise floors 3e-4 and 3e-3, time.

# Second test, 25 December 2026, 19:07 (IST): a second design and later days

## Why a second test

The first test (above) gave a clear answer that UPT did not want: with 0, 3 and 6 lost sensors its CRPS was 4.5 to 5.1% higher than
that of the matched transformer. The repetitions with other seeds and with longer training (entry of 14:21) showed in addition that
its lead on failures that were not part of the training depends on the seed and shrinks with longer training. Both results stay in
the paper as they are. This section describes what was changed because of them and how the changed design is tested once, on
days that no part of the project has seen.

## What was found on the development windows (networks usgs_ny, usgs_wa, dwd_p, aurn_pm25, before 10 September 2026)

All ratios are CRPS ratios, averaged over 92 groups; the numbers in brackets are 95% intervals. No test window was used.

1. *Where the loss comes from.* It comes from the rivers alone. There, 75 and 91% of the readings of a query repeat a value of the
   same sensor in the calibration window exactly (pressure 33%, PM2.5 26%; `readings.py`). A pool of Gaussian worlds cannot express
   this.
2. *Mosaic states* (`mosaic.py`, `JointNet(mosaic=32, use_repeat=False)`) replace the 48 repeat worlds. In state i every sensor
   shows, on its own, the value that it had in calibration row k with probability A[p, i, k], exactly or nearly. The written object
   is still one density. The log density of the readings rises by 0.38 nats per reading, and the density alone (n_any, 3,000 steps)
   reaches the matched transformer (a_plain, 3,000 steps) without failures and is better with failures: 0.982, 0.977, 0.967,
   0.952, 0.950 with 0, 3, 6, 8, 10 lost sensors (every 4th window).
3. *Imagined readings* (`complete.py`). The matched transformer answers complete rows, in which the density has filled in the lost
   readings, and is not told which ones are real. The mean of its answers is again a set of conditionals of one joint density.
   Half the density and half these answers, with constant weights, is the new UPT: 0.967, 0.968, 0.964, 0.955, 0.958 against one
   matched transformer. Two matched transformers averaged, which have as many weights, reach 0.990, 0.991, 0.988, 0.978, 1.008
   (o_plain with the seeds 1 and 2; every 16th window).
4. *Tried and not used, because nothing was gained:* rounding of the imagined readings to reporting steps; a critic that weights the
   imagined rows, trained with a ranking loss, with a regression on hidden features (as in joint-embedding predictive
   architectures), with the log loss of the target, or with sums of these (at most 0.3%, as much as more imagined rows give); a
   reader trained further on imagined rows (0.3%); a density trained without removed sensors (0.5% worse without failures, 2.6%
   worse with 10 lost); two mosaic states per calibration row (0.1 to 0.7% worse); a three times larger weight of
   the likelihood of the readings (1% worse without failures, 0.6% better with 10 lost); a teacher that sees all sensors (no gain
   for the density; the matched transformer gains 1 to 2%).
5. *Imagined rows drawn evenly.* The worlds of the 16 rows of a query are drawn from 16 slices of equal probability, ordered by their
   mean answer. With 16 rows the error is then within 0.2% of that with 64 rows.

## Final design and networks

UPT = half the density of a writer, conditioned on the surviving readings, and half the mean answer of a reader to 16 imagined
complete rows of the same writer. The weights are constant and equal, no other number is tuned.

| name | command | seeds |
|---|---|---|
| g_joint_s1, s2, s3 (writers) | `train.py --model joint --split full --steps 10000`, mosaic=32, use_repeat=False, up to eight lost sensors in training | 1, 2, 3 |
| f_plain_s1, s2, s3 (readers) | the matched transformers of the first test, unchanged | 1, 2, 3 |
| h_joint, h_plain (writer and reader that never see a failure) | the same commands with `--drop none` | 1 |

"Never see a failure" means that no sensor is removed in training. The records themselves have gaps: 1.5% of the readings of the
training queries are missing, and 98% of the queries miss at most one.

The exact commands are in `colab/remote_final.py` (`--only g_,h_`). The networks are trained on the source periods; the 48 test
targets of every network are never training targets. No further network is trained, and none is replaced, except that a training
run that stops with an error is started again with the same command.

Before the new data are downloaded, the final networks are scored on a part of the development windows (results/second_dev). This
only tests the scripts from end to end: the targets of these windows were training targets of the final networks in earlier months,
and nothing is chosen from the outcome.

## Data

The seven networks of the first test and their 48 test targets, on the days from 13 October to 23 December 2026. No value of these
days has been read, printed or stored when this section is pushed. The download code was tried on days of the first test (1 to 12
October). The files of the German and the British service contain the whole year, so they passed through the memory of the computer
in this trial, but only the days before 13 October were read out of them. The American service was asked for the days before 13
October, and once for the last two hours of one gauge, of which only the status and the size of the answer were printed.

The trial showed that the air pressure is unchanged, while about half of the river gauges and most PM2.5 stations differ from the
first download, because their publishers revise recent data. The new data are therefore frozen as they are on the day of the
download (`fetch_second.py`, digests in `data_snapshots/second`).

Windows (`second.py`): three days for the rivers (24 per network), seven days for weather and air quality (10 per network), from 13
October on without gaps, 48 targets each; 112 groups of one network and one window, at most 5,376 windows. The input sensors
are those of the first test. Windows with fewer than 96 readings of the target are left out, as before. All windows are scored.
The calibration rows, the queries and the 20% hidden calibration cells are drawn as before with a new random seed. In every query
0, 3, 6 or 9 further sensors are lost in one random order, and at least one reading stays.

If a server does not answer, the download is repeated until all seven networks are complete. Nothing is scored before that.

## Systems

* UPT_s (s = 1, 2, 3): writer g_joint_s and reader f_plain_s; 1.8 million weights together.
* Pair_s: the average of the free answers of f_plain_s and f_plain_(s+1) (after 3 comes 1), which are told which sensors are lost;
  as many weights as UPT_s and the same training data.
* UPT_never: writer h_joint and reader h_plain, which have never seen a lost sensor.
* UPT_all: the three writers as one density and the three readers, each with 16 imagined rows.
* TabPFN-3.5 with the settings of the first test, on every third target of a network (16 of 48, in the order of their names), because
  of its price. UPT_all is scored on the same windows. TabPFN-3.5 is undefined for calibration windows with a constant target;
  these windows are left out of all comparisons with it. The licence key of TabPFN-3.5 that was stored for this project is rejected by
  its server since 25 December 2026 (error 401), and only its owner can renew it. The comparisons B are therefore computed as soon as
  a new key is available, with the scripts and windows described here. A and C do not wait for them. If there is no new key, the
  paper says that B was planned and not carried out.

## Comparisons (once)

Score: the CRPS of a window divided by the standard deviation of its calibration targets, as in the first test. The scores of the
three seeds are averaged. For every group the logarithm of the ratio of the mean scores of two systems is computed, and the mean
over the groups gets a two-sided t interval.

Primary comparisons (eleven, Bonferroni: 99.55% intervals, joint level 95%):

* A. UPT_s against Pair_s (mean over the three seeds) with 0, 3, 6 and 9 lost sensors.
* B. UPT_all against TabPFN-3.5 with 0, 3 and 6 lost sensors.
* C. UPT_never against Pair_1, which was trained with up to eight lost sensors, with 0, 3, 6 and 9 lost sensors.

UPT is called more accurate than the other system where the whole interval lies below one, and less accurate where it lies above
one. The tie is called free of charge at a number of lost sensors if the upper end of interval A is at most 1.01. All eleven are
reported whatever they show, next to the results of the first test.

Secondary (95% intervals, descriptive): log loss at the reporting step, squared error and coverage; results per network; intervals
with 2 and 4 consecutive windows of a network counted as one group, and Wilcoxon tests; the parts of UPT alone (density, imagined
answers), the untied average of the density and the free answers; the first design; the matched transformer trained without
failures; the closed-form Gaussian; TabPFN-3.5 as the reader of UPT_all; computing time.

The scripts `fetch_second.py`, `second.py`, `score_second.py`, `tabpfn_second.py` and `analyze_second.py` are pushed before or together
with this section. The design is not changed after the data have been downloaded. If a script turns out to contain an error, the
error, its correction and the results before and after it are reported here.

## Data as downloaded, 25 December 2026, 19:48 (IST), before the scoring

The download began after this section had been pushed (commit 2c0a7dc, 19:08) and ended at 19:46. Three stations of the temperature
network did not deliver data at first, one of them because its server broke off the connection eight times. `fetch_second.py` got an
option for this case (`--missing`: ask again for the stations without new data). It was used for all networks whose stations
had gaps of this kind; one more station of the temperature network answered, everywhere else nothing changed. All seven networks are complete.

| network | stations with data | digest of the values | windows | digest of the windows |
|---|---|---|---|---|
| usgs_ny_f | 231 of 233 | ba1004e952295091 | 1118 of 1152 | afcdb82d4f52cfc4 |
| usgs_wa_f | 193 of 197 | d8196774ed43e4a9 | 1140 of 1152 | 787286fe781b0351 |
| usgs_q_f | 237 of 237 | 8c7619595976b7e8 | 1149 of 1152 | e89b03b5c4313503 |
| dwd_p_f | 195 of 195 | 94b96edb01a1e768 | 479 of 480 | 71970d01f3f1c3f0 |
| dwd_t2m_f | 367 of 369 | 320192219f1da5bc | 468 of 480 | ab9cbb6d2615af14 |
| aurn_pm25_f | 137 of 138 | 6dc9d389931e7de2 | 469 of 480 | d11dade85c5aa211 |
| aurn_no2_f | 134 of 134 | 62755834efc6f8f5 | 478 of 480 | d15c86fcd63879f7 |

Together 5,301 of 5,376 planned windows in 112 groups. The others have fewer than 96 readings of the target.

## After the scoring of the second test, 25 December 2026, 23:00 (IST)

All systems of A and C were scored once, between 19:48 and 19:53, with the scripts and windows described above. Of the five scripts named
there, only `fetch_second.py` was changed after this protocol had been pushed (option `--missing`). CRPS ratios with 99.55% intervals and the P values of the two-sided
paired t test over the 112 groups:

| lost sensors | A: UPT / two matched transformers | C: UPT that never saw a failure / two matched transformers trained with failures |
|---|---|---|
| 0 | 0.999 [0.993, 1.005], P = 0.67 | 1.003 [0.996, 1.010], P = 0.29 |
| 3 | 0.996 [0.990, 1.002], P = 0.061 | 1.005 [0.998, 1.013], P = 0.034 |
| 6 | 0.989 [0.983, 0.996], P = 3.5e-6 | 1.012 [1.003, 1.020], P = 2.2e-4 |
| 9 | 0.961 [0.949, 0.974], P = 1.0e-14 | 0.999 [0.990, 1.009], P = 0.88 |

By the rule above, UPT is more accurate than two matched transformers with 6 and 9 lost sensors, UPT that never saw a failure is less
accurate than its counterpart with 6 lost sensors, and the tie is free of charge at all four numbers of lost sensors. B was not carried
out, because there is no new licence key. TabPFN-3.5 as the reader of UPT_all, a planned secondary analysis, is missing for the same reason.
(B was carried out on 26 December 2026, after the owner of the key had renewed it; the outcome is in the section "Comparisons B of the second test" near the end of this file.)

The following was added after the design had been fixed. It is not part of the plan above, and nothing was chosen from its outcome:

1. `check_second.py`: second computation of A and C, permutation test, windows with a constant target left out, one network left out at a
   time, other weights of the groups (19:58). `exact_second.py`: the CRPS with all 735 components of the writer's answer instead of the 256
   heaviest, on four queries of one window per group (22:56). The CRPS of UPT changes by at most 0.03%. The averages of three networks,
   which were scored on every third target, have up to 2,199 components; their CRPS changes by at most 0.2% (23:12, two queries).
2. `variants.py`: one reader with several writers, on development windows: the writer of UPT, the writer of UPT-G, and the closed-form
   Gaussian model of the window. The first two were scored at 19:54, the Gaussian at 22:50.
   The writer of UPT was also scored with 64 instead of 16 imagined rows (finished at 23:43): the CRPS of UPT falls by at most 0.2%.
3. `readers.py`: imagined readings for a linear regression, a random forest, a Gaussian process and TabICLv2, on development windows.
4. `tabicl_second.py`: TabICLv2 on every third target of the second test, by itself and with imagined readings. It was added because
   TabPFN-3.5 could not be run. It is described as an addition in the paper and has no part in the eleven comparisons.
5. The numerical check of the theorem on imagined readings (`theory/imagined.py`) had an error: it kept the answer of an early stage
   of the sampling where that answer looked certain, which favours answers that are too large by chance. The corrected version chooses the
   number of samples in a separate trial. The excess losses of the 256 patterns became larger by 0.006 nats on average and by at most 0.016; the largest of them is
   0.011 before and after. The paper contains the corrected values. The
   number D in `theory/patterns.py` had a choice of the same kind. After its correction no printed value changed.
6. `fill_in.py`: the log loss per lost reading of the three densities of item 2, on the same windows (23:06).
7. `theory/check_combined.py`: the bound that follows from Theorems 3 and 4 together, on 20,000 random Gaussian laws (23:05).
8. `outages.py`: failures in groups, on development windows. **Written at 23:09, before these runs had started.** Both tests remove sensors at
   random and anew for every query. Here all queries of a window lose the same 3, 6 or 9 sensors, in one of two orders: `best`, the sensors
   with the highest absolute correlation with the target over the calibration rows first, or `block`, a random sensor together with the
   sensors whose readings are correlated most with its own. Networks, windows and score are those of item 2. Compared are UPT, its two
   parts, and UPT that never saw a failure, each with the free answers of the matched transformer that was trained with randomly lost
   sensors, by the ratio of the CRPS with a 95% interval over the 92 groups. The result will be reported in the paper whatever it shows.
   **Result (01:06 on 26 December).** With 3, 6 and 9 lost sensors, the CRPS of the matched transformer is 1.212, 1.485, 2.329 times its value
   without a failure for `best`, 1.090, 1.332, 2.106 times for `block` and 1.065, 1.201, 1.710 times for random failures. UPT divided by the matched
   transformer: `best` 0.954 [0.943, 0.965], 0.934 [0.922, 0.947], 0.940 [0.927, 0.953]; `block` 0.959 [0.949, 0.968], 0.939 [0.927, 0.951], 0.931
   [0.919, 0.944]; random failures 0.971, 0.967, 0.945. The lead of UPT is thus larger when sensors fail in groups. UPT that never saw a failure,
   divided by the same transformer: `best` 0.964, 0.957, 0.973; `block` 0.965, 0.961, 0.963. The free answers of its reader: `best` 1.062, 1.171,
   1.382; `block` 1.038, 1.167, 1.370.
9. `later.py`: queries after the calibration, on development windows. **Written at 23:29, before these runs had started.** In training and in both
   tests, the 96 instants of a window are divided into calibration rows and queries at random. In operation the calibration comes first. Here the
   same 96 instants are put in the order of time: the first 48 are the calibration rows, the last 48 the queries. This is harder for every method:
   the mean of the target moves by about 1.6 calibration standard deviations (median over the windows of three of the four networks; 0.6 for
   PM2.5), against 0.1 to 0.2 with the random division. No network was trained for it. Networks, windows, score and random losses of sensors are
   those of item 2, and the comparisons are those of item 8. The CRPS of the matched transformer in the units of the target is also compared with
   its CRPS under the random division. The result will be reported in the paper whatever it shows.
   **Result (00:05 on 26 December).** The CRPS of the matched transformer, in the units of the target, is 2.43, 2.38, 2.29 and 2.04 times as large as
   with the random division (0, 3, 6 and 9 lost sensors). UPT divided by the matched transformer: 0.954 [0.931, 0.978], 0.954 [0.928, 0.979],
   0.956 [0.927, 0.985] and 0.968 [0.940, 0.998]. The gain comes from air pressure (0.857, 0.852, 0.851, 0.844); on the other three networks it
   is 0.987 to 0.996 with up to six lost sensors and 1.009 to 1.019 with nine. The central 90% intervals of all networks are far too narrow on
   the rivers: they contain 60 to 73% of the targets.
10. Further training for later queries (`train.py --later --start`, networks l_joint and l_plain of `colab/remote_final.py`). **Written at 00:06 on
   26 December, after the result of item 9 was known and before this training had started.** The networks n_any and a_plain are trained for
   1,000 further steps on windows of the source periods whose 96 instants are in the order of time, with a peak learning rate of 0.0005 and
   otherwise unchanged settings. The targets of the development windows stay excluded. No other setting is tried. Windows, failures and
   score are those of item 9. Compared are UPT and its two parts with the matched transformer after the same further training, every system with
   itself before that training, and the coverage of the central 90% intervals. The result will be reported in the paper whatever it shows.
   **Result (00:36 on 26 December).** The CRPS of the matched transformer is 0.895, 0.888, 0.883 and 0.876 times its value before this training
   (0, 3, 6 and 9 lost sensors), that of UPT 0.924, 0.927, 0.924 and 0.909 times. On the rivers, the central 90% intervals of the two systems now
   contain 85 to 87% of the targets (61 to 73% before). UPT divided by the matched transformer: 0.986 [0.973, 0.999], 0.995 [0.983, 1.006],
   1.001 [0.991, 1.011] and 1.005 [0.996, 1.014]. After this training the two systems are thus about equally accurate. On the rivers in
   Washington, UPT is the less accurate one, by 1.4 to 4.0%.
11. One larger matched transformer (network b_plain of `colab/remote_final.py`). **Written at 00:14 on 26 December, before this training had
   started.** UPT consists of two networks and has been compared with the average of two matched transformers, but not with a single one of the
   same size. The matched transformer is therefore trained with eight instead of four blocks (1.67 million weights; UPT has 1.81 million) for
   3,000 steps with the settings of a_plain, without the targets of the development windows. No other size or setting is tried. It is scored on
   the 550 development windows with sensors lost at random. Compared are its free answers, those of a_plain, and UPT (n_any and a_plain), as
   ratios of the CRPS over the 92 groups. The result will be reported in the paper whatever it shows.
   **Result (00:54 on 26 December).** With 0, 3, 6 and 9 lost sensors, the transformer with eight blocks divided by the one with four: 0.992 [0.988,
   0.996], 0.995 [0.990, 0.999], 0.994 [0.990, 0.997], 0.992 [0.987, 0.996]. UPT divided by the transformer with eight blocks: 0.977 [0.971, 0.983],
   0.976 [0.970, 0.982], 0.974 [0.966, 0.981], 0.952 [0.943, 0.962]; UPT is better in 75, 75, 72, 81 of the 92 groups. Twice the blocks thus lower
   the CRPS by 0.5 to 0.8%, and UPT stays more accurate.

Correction to "Tried and not used" above: the critic trained with the log loss of the target lowers the CRPS by up to 0.4%, not 0.3%. The
imagined rows in that comparison were still drawn independently of each other (item 5 of the same list came later).

# Third test, 26 December 2026, 10:28 (IST): silent failures, certified intervals and networks never seen

## Why a third test

The two tests above have three gaps, which the paper names as limits. (1) UPT must be told which sensors have failed. (2) The theorems do not
give a number for real data, because the true law of the readings is unknown. (3) Both tests use networks and targets that also supplied the
training data, on later days. This section describes what was added to close these gaps and how it is tested once. **No network is trained
for it, and the networks of UPT are those of the second test, unchanged.**

## What is new

1. *Answers without being told* (`silent.py`, Theorem 5). A failed sensor may go on reporting false readings. The written density gives every one of the
   2,048 possible sets of failed sensors its probability given the report, by Bayes' rule: the chance of the set, times the density of the
   readings of the other sensors, times a broad density for the false readings. The answer is the mean of the answers under all sets with
   these weights. From report to report the set changes as a Markov chain with one factor per sensor, and the sum over all states is exact.
   UPT has never seen a false reading in training.
   Settings, the same for all networks: chance of a fault at the first report .05, of a new fault .01 and of a recovery .1 per report, density of
   false readings Cauchy with a width of 2 calibration standard deviations. The 16 most probable sets are answered, with 16 imagined rows in all.
2. *Certified intervals* (`certificate.py`, Theorem 6). For a target level of 1 - a, intervals are made from the 48 calibration rows by leaving out each row once.
   They cover the target with probability at least 1 - 2a under every set of surviving sensors at once, whatever the cause of the failures is
   ("announced"), and, as a union over all sets of P - k sensors, although up to k sensors report false readings of any kind ("silent"). The
   only condition is that the calibration rows and the report are exchangeable. The main level is a = .05 (guarantee 90%).

## What was found on the development windows (days before 10 September 2026)

*Silent faults* (`score_third.py`, 96 windows in 92 groups). Faults of five kinds are put into the reports of a window (`faults.py`): a sensor freezes, is shifted, drifts,
becomes noisy or shows spikes, from an unknown instant on. CRPS relative to two matched transformers that are told, without a fault:

| | no fault | 1 sensor | 2 sensors | 3 sensors |
|---|---|---|---|---|
| UPT, not told | 0.995 | 1.004 | 1.011 | 1.028 |
| two matched transformers, told which readings are false | 1.000 | 1.013 | 1.020 | 1.031 |
| two matched transformers, trained further on these five kinds of faults, not told | 1.002 | 1.035 | 1.092 | 1.132 |
| two matched transformers with a classical detector | 1.017 | 1.043 | 1.055 | 1.069 |
| two matched transformers that take all readings as true | 1.000 | 1.224 | 1.683 | 1.756 |

The settings above were chosen on 64 of the development windows with faults that were the same in all reports; the optimum is flat. The memory from
report to report helps where faults last (it recognizes 76 to 79% of the false readings instead of 61 to 65%) and costs up to 1.6% on PM2.5 without a fault.

*Certified intervals* (`certify.py`, 124 windows, a = .05).
The target is covered under all 2,048 sets of surviving sensors at once in 97.7% [95.8, 99.6] of the reports. Ordinary leave-one-out intervals with one threshold per set,
which are valid only if the failures do not depend on the readings, reach 58.8%. The certified intervals are 2.2 to 2.5 times as long. The target is covered whatever one silent sensor reports in 95.7% [94.0, 97.3] of
the reports (length 1.84 times that of an interval that takes all readings as true) and whatever two silent sensors report in 95.5% [93.6, 97.3] (2.31 times). Under the most harmful single false reading, the nominal
90% intervals of UPT's density cover 60%, those of the matched transformers 54% and those of the fault-trained ones 70% of the targets.
The strangeness of a target under a set of sensors contains the misfit of the readings with a factor of .5; without this term, one false reading made the intervals 1.9 to 2.0 times as long, with it 1.4 to 1.7 times (40 windows).

The first version of this experiment restricted only the reports, and not the calibration rows, to complete readings, and chose the reports by their
place in time. Calibration rows and reports were then not exchangeable. This was found while the proof was written; that run was stopped, and
both are now drawn at random from the complete rows.

## Frozen systems

UPT: writer g_joint_s1, reader f_plain_s1. Two matched transformers: f_plain_s1 and f_plain_s2, averaged, with as many weights as UPT. The same two after 3,000
further training steps on the source periods with silent faults of the same five kinds and sizes as in the test (q_plain_s1, q_plain_s2, `train.py --silent
--start`). All were trained before any data of this test were downloaded. The second and third seed are not scored: in the second test, the three
seeds gave the same picture.

## Data

Twelve sensor networks in seven countries (`fetch_third.py` lists the services and licences). Two of the quantities, river flow and fine particles, were part of the training in other
countries. The other ten were not: levels of rivers, waterways and the sea, output of wind farms, humidity, speed of road traffic, ozone, wind speed, dew point and wave height.

| network | quantity and place | step | window |
|---|---|---|---|
| ca_flow | river flow, Canada | 30 min | 3 days |
| gb_level | river level, England | 30 min | 3 days |
| de_level | level of waterways, Germany | 30 min | 3 days |
| us_tide | sea level, United States | 30 min | 3 days |
| gb_wind | output of wind farms, Great Britain | 30 min | 3 days |
| at_humid | relative humidity, Austria | 30 min | 3 days |
| us_speed | speed of road traffic, New York City | 30 min | 3 days |
| in_pm25 | fine particles, India | 1 h | 7 days |
| us_ozone | ozone, North America | 1 h | 7 days |
| se_wind | wind speed, Sweden | 1 h | 7 days |
| us_dew | dew point, Midwest of the United States | 1 h | 7 days |
| us_wave | wave height, buoys of the United States | 1 h | 7 days |

They were chosen by one criterion, an open service that delivers the days needed without an account. One candidate, road traffic in England, was
dropped because its service has no data after June 2026, and New York City took its place. No candidate was dropped for any other reason.

*Selection days, 26 November to 2 December 2026* (wind farms: 27 October to 2 November). These data have been downloaded and are part of this commit. They
decide: the stations (readings on at least 80% of the grid, at most 240 per network, drawn at random), 24 targets per network (drawn at random from
the stations with at least ten different values), and the inputs of every target (the eleven other sensors with the largest absolute correlation; a
sensor that repeats more than half of the target's readings is left out as a copy). The programs were tried on windows of these days.

*Test days, 3 to 23 December 2026* (wind farms: 3 to 23 November, because their metered output is published three to four weeks later). **No value of these days has been downloaded, read or
printed when this section is pushed.** Windows without gaps: seven per network with three days, three per network with seven days; 64 groups of
one network and one window, at most 1,536 windows. 48 calibration rows and 48 reports at random instants, the reports in the order of time. Missing readings stay
missing, nothing else is hidden. A window is left out if the target was measured at fewer than 96 instants or shows fewer than five different values in the calibration
rows. If a service does not answer, the download is repeated.

## Comparisons (once)

Score: the CRPS divided by the standard deviation of the calibration targets, averaged over the reports of a window and over the windows of a group; the logarithm of the ratio of
two systems is averaged over the groups, with a two-sided t interval (`analyze_third.py`).

Primary comparisons (eleven, Bonferroni: 99.55% intervals, joint level 95%):

* A. *Announced failures in new networks.* UPT against two matched transformers with 0, 3, 6 and 9 lost sensors; all are told which.
* B. *Silent faults.* UPT, not told, against the two transformers that were trained on such faults, with 1, 2 and 3 faulty sensors.
* C. *The worth of being told.* UPT, not told, against the two matched transformers that are told which readings are false, with 0, 1, 2 and 3 faulty sensors.

UPT is called more accurate than the other system where the whole interval lies below one, and less accurate where it lies above one. In C, UPT is called as good as a system that is
told if the upper end is at most 1.02. The paper says "in networks that were not part of the training" only together with the second analysis: the logarithms are averaged
within each network first, and a 95% interval is computed with the twelve networks as units.

* D. *Certified intervals* (`certify.py`, every second window such that all targets take turns, a = .05 and .1). The share of reports whose target is covered (1) under all 2,048 sets of
  surviving sensors at once, (2) whatever one silent sensor reports, (3) whatever two silent sensors report. By Theorem 6 each is at least 1 - 2a in expectation. The theorem would be contradicted if a 95%
  interval lay below this value. The price is the length relative to intervals that take all readings as true. For comparison: the share of reports for which the nominal 90%
  intervals of UPT's density, of the matched and of the fault-trained transformers still cover the target under the most harmful single false reading (11 sensors, 25 values from -6
  to 6 standard deviations).

Secondary (95% intervals, descriptive): all other systems of `score_third.py`; the kinds of faults; reports with and without a false reading; which false readings are recognized,
by their size; coverage of the central 90% intervals; the price of not being told in nats; results per network.

* E. *Real failures* (`lab.py`). In March 2004 the batteries of 54 temperature sensors in the Intel Berkeley Research Lab ran down. Below about 2.3 volts a sensor keeps sending, and its
  temperatures climb to 122 degrees within hours. The systems are calibrated once, on 48 half hours of 5 to 9 March, when 51 sensors were healthy (at least 2.4 volts), and then run through all half hours
  of 10 to 21 March. Every one of the 51 sensors is a target once. The systems that are told get the voltage: readings sent with less than 2.4 volts are dropped. Reported are the CRPS of all systems by day and by the number of false
  inputs (below 2.4 volts and more than five degrees from the median of the healthy sensors), the ratios with the targets as units, the false readings that are recognized, and the
  certified intervals, for which the guarantee does not hold here, because the reports come after the calibration. Only temperatures and voltages were looked at before this
  section was pushed; the program was tried on 7 to 9 March for one target. An earlier method of this project was developed on these data with the faulty readings removed; the networks of UPT never saw them.

All results are reported whatever they show. The scripts `fetch_third.py`, `third.py`, `faults.py`, `silent.py`, `certificate.py`, `score_third.py`, `certify.py`, `lab.py` and `analyze_third.py` are pushed with this
section. The design is not changed after the data have been downloaded. If a script turns out to contain an error, the error, its correction and the results before and after it are
reported here.

**Data as downloaded, 26 December 2026, 10:29 to 10:35 (IST), before the scoring.** The table gives for every network the stations with data, the share of the station-instants with a
reading, the digest of the values (`{network}_test.json`), the windows built by `third.py` and their digest. There are 1,410 windows of 1,536 planned ones in 60 groups of network and period.

| network | quantity | stations | % read | digest of the values | windows | groups | digest of the windows |
|---|---|---|---|---|---|---|---|
| ca_flow | river flow, Canada | 239 of 240 | 97.1 | ce196dbbbd063b63 | 162 of 168 | 7 | 90be63f5da9c5ffa |
| gb_level | river level, England | 240 of 240 | 99.8 | fa894c865e42a1c5 | 167 of 168 | 7 | 8fed4b8679a6d6f3 |
| de_level | waterway level, Germany | 240 of 240 | 99.6 | 7ecf59906dfd0870 | 158 of 168 | 7 | 91124672f77816a5 |
| us_tide | sea level, United States | 239 of 239 | 99.7 | 082ede5f265fdf18 | 168 of 168 | 7 | 47be98acbe2a021a |
| gb_wind | output of wind farms, Great Britain | 222 of 222 | 100.0 | e4e48280c5a978a7 | 166 of 168 | 7 | f457a05667ab3b26 |
| at_humid | relative humidity, Austria | 240 of 240 | 99.8 | b0d94f5a14e28951 | 168 of 168 | 7 | 576c71951e488043 |
| us_speed | speed of road traffic, New York City | 82 of 82 | 39.6 | 7e54d56115761757 | 70 of 168 | 3 | 3bfa857da747afff |
| in_pm25 | fine particles, India | 172 of 172 | 81.4 | 84707887bacbf294 | 72 of 72 | 3 | b049bf477c9ad60f |
| us_ozone | ozone, North America | 235 of 240 | 91.4 | 0fa9e1799925fe38 | 69 of 72 | 3 | 566a64b0368f902f |
| se_wind | wind speed, Sweden | 179 of 179 | 99.6 | e30b5e0095672ce2 | 72 of 72 | 3 | 6fb85a8ea5de4a83 |
| us_dew | dew point, Midwest of the United States | 239 of 240 | 96.4 | c153c4ba3302df32 | 72 of 72 | 3 | 4e6617f3ab372f70 |
| us_wave | wave height, oceans and lakes around the United States | 155 of 155 | 97.5 | 27912053cc157c56 | 66 of 72 | 3 | aee3f2bd190f48ec |

Three remarks, all written before any system was scored. (1) The feed of the New York speeds ends on 11 December, so only three of its seven periods can be used. (2) The Indian feed has gaps, and it ends on
22 December. (3) Four readings of the German water levels are 99,999 cm, an impossible value that a station reports at a single instant between two normal ones. One of them is an input of one report in one of the windows (15 to
18 December, target 9598e4cb). No system is told about it. It stays in the data as it is, because the programs are not changed after the download. Inputs are limited to 20 calibration standard deviations
by the rule that has been used in all tests (`data.standardize`). The primary comparisons are repeated without this window as a check.

## After the scoring of the laboratory (part E), 26 December 2026, 10:48 (IST)

`lab.py` ran from 10:30 to 10:43, after the push of the protocol. **One error of the script was found.** The record has the temperatures of sensor 28 but not its voltage in this period, so none of its
readings can be called healthy, and as a target it has no report that can be scored. The function `certified` did not expect this, and the program stopped with an error message. The function now returns empty arrays in
this case. The targets that this part of the run had not reached were then scored with the corrected program. No number that had been computed before was changed or computed again. The results are those of the other
50 targets.

Means over the targets that have such reports; ratios with the targets as units, 95% intervals:

| CRPS in standard deviations of the calibration targets | all | no false input | 1 | 2 | 3 or more | UPT / system, all reports | UPT / system, reports with a false input |
|---|---|---|---|---|---|---|---|
| reports | 17,290 | 13,963 | 1,888 | 1,162 | 277 | | 3,327 |
| UPT, not told | 0.085 | 0.083 | 0.074 | 0.116 | 0.100 |  |  |
| UPT, not told, every report judged alone | 0.084 | 0.082 | 0.074 | 0.113 | 0.100 | 1.014 [0.990, 1.038] | 1.000 [0.975, 1.027] |
| UPT, told by the voltage | 0.088 | 0.083 | 0.082 | 0.132 | 0.213 | 0.964 [0.926, 1.005] | 0.850 [0.771, 0.937] |
| UPT, takes all readings as true | 0.130 | 0.082 | 0.242 | 0.456 | 0.766 | 0.681 [0.607, 0.765] | 0.258 [0.211, 0.314] |
| two matched transformers, told by the voltage | 0.092 | 0.087 | 0.085 | 0.140 | 0.218 | 0.930 [0.889, 0.973] | 0.816 [0.739, 0.901] |
| two matched transformers, trained on synthetic faults, not told | 0.098 | 0.088 | 0.111 | 0.167 | 0.265 | 0.884 [0.848, 0.922] | 0.660 [0.586, 0.743] |
| two matched transformers with a classical detector | 0.097 | 0.095 | 0.084 | 0.124 | 0.119 | 0.900 [0.868, 0.932] | 0.917 [0.860, 0.979] |
| two matched transformers with the weights of UPT for the sets | 0.088 | 0.086 | 0.076 | 0.119 | 0.105 | 0.971 [0.958, 0.985] | 0.965 [0.939, 0.991] |
| two matched transformers with weights from a Gaussian model | 0.102 | 0.103 | 0.086 | 0.111 | 0.100 | 0.844 [0.800, 0.891] | 0.902 [0.844, 0.963] |
| two matched transformers, take all readings as true | 0.258 | 0.085 | 0.604 | 1.358 | 2.762 | 0.430 [0.342, 0.539] | 0.117 [0.086, 0.159] |

UPT recognizes 99.2% of the 13,271 false readings and calls 1.8% of the 195,021 other readings false; the classical detector 99.2% and 5.1%; UPT without a memory from report to
report 98.8% and 0.5%. The memory brings no gain here. The systems that are told drop every reading that was not sent with at least 2.4 volts, also readings that are still right: of the 17,412 inputs of scored reports
with a lower voltage, 12,361 are within five degrees of the median of the healthy sensors, and 7,317 more inputs have no voltage in the record. This is one reason why UPT, which is not told, can be more accurate than they are.
The voltage is therefore an imperfect witness, and this comparison does not mean that knowing the failures is worse than not knowing them. Without the 14 targets that have sensor 28 as an input, the ratios of UPT to the two matched
transformers that are told stay the same (0.933 for all reports, 0.816 for reports with a false input).

Share of targets inside the certified intervals, in brackets the share of alarms (empty intervals, which count as not covered), for every eighth report with all readings (774, 88, 72, 16 reports):

| intervals, a = .05 | no false input | 1 | 2 | 3 or more |
|---|---|---|---|---|
| all readings taken as true | 93% (0%) | 77% (0%) | 76% (0%) | 69% (0%) |
| one reading may be false | 99% (0%) | 97% (0%) | 42% (54%) | 6% (94%) |
| two readings may be false | 100% (0%) | 99% (0%) | 97% (0%) | 75% (25%) |

If more readings are false than the interval allows for, it mostly raises an alarm. The guarantee does not hold here, because the reports come after the calibration.

**A further check of the laboratory, added after the scoring (26 December 2026, 11:05).** The systems that are told in the table above drop every reading with a low or unknown voltage. `check_lab.py` tells the two matched transformers and UPT
exactly which readings count as false (sent with less than 2.4 volts and more than five degrees from the median of the healthy sensors) and lets them keep all others. No network is changed, and the scores of the table are not computed again.

| UPT, not told, divided by | all reports | no false input | with a false input |
|---|---|---|---|
| two matched transformers, told by the voltage | 0.930 [0.889, 0.973] | 0.965 [0.931, 1.001] | 0.816 [0.739, 0.901] |
| two matched transformers, told exactly | 0.948 [0.898, 1.001] | 0.976 [0.938, 1.016] | 0.874 [0.809, 0.945] |
| UPT, told exactly | 0.987 [0.951, 1.025] | 1.009 [0.974, 1.045] | 0.899 [0.838, 0.964] |

UPT is thus more accurate without this knowledge than with it when an input is false. The reason seems to be that the limit of five degrees comes too late for a sensor whose battery fails gradually: when a reading is one to five degrees away from the
median, UPT, which never sees a voltage, distrusts it in 36.7% of 3,989 cases if the battery is low and in 3.2% of 43,141 cases if it is not.

## Planned while the scoring of the twelve networks was running, 26 December 2026, 11:15 (IST), before any of its results was read

Both analyses are descriptive (95% intervals). They change none of the primary comparisons and none of the systems.

1. *The calibration first* (`later_third.py`). In the three tests, calibration rows and reports are random instants of a window. In operation the calibration comes first. For every fourth window of the
   twelve networks, such that all targets take their turn (351 windows), the same 96 instants are put in the order of time: the first 48 are the calibration rows, the last 48 the reports.
   `score_third.py` and `certify.py` are then run without any change: announced failures, silent faults, certified intervals. The certified intervals have no guarantee here, because calibration rows
   and reports are not exchangeable. On the development windows of the first networks, UPT had no clear lead under this condition (`results/later.json`), and the 90% intervals of all systems were too short.
2. *The chosen numbers of the silent mode* (`settings.py`), on development windows only: each number is halved and doubled, and 4, 8 or 32 instead of 16 sets are answered.

## Planned after the scoring of the twelve networks had finished, 26 December 2026, 14:16 (IST), before any of its results was read

*Order of events.* The scoring ran from 10:37 to 13:39 (IST). It was stopped once, at 12:19, when five networks were complete, because of a time limit of the machine, and started again
for the other seven with the same program and the same seeds. The scores lie in files. Until this section was pushed, nobody had read more of them than the number of windows; the
analysis program had not been started.

The three analyses are descriptive (95% intervals). They change none of the primary comparisons and none of the systems. The hypotheses are written down here so that they can fail.

3. *Silent faults of kinds that no network has seen* (`unseen.py`). The rivals `pair_trained` have learned the five kinds of faults of part B; the batteries of the laboratory failed in another way.
   Six further kinds are put into the reports of every second window: readings that arrive 3 to 12 reports late, sensors that report under each other's names, a wrong gain, a shift that grows
   faster and faster, a common shift of all faulty sensors from the same report on, and constant error codes. One kind is drawn per window; 1, 3 or 5 of the 11 sensors fail. Systems and scores
   are those of the silent part. On 96 development windows, UPT's CRPS divided by that of the transformers trained on faults was .954 [.929, .980], .889 [.839, .943] and
   .792 [.718, .874]; by that of transformers with a classical detector .967, .925 and .670; by that of transformers that are told .991, 1.016 and 1.048 (first version of the program; in it, a
   late or exchanged reading that was missing counted as the mean). Hypothesis: with five faulty sensors, UPT's error is at least a fifth lower than that of the transformers trained on faults.
4. *Certified diagnosis* (`diagnose.py`, Theorem 6, part (c)). If at most k readings of a report are false, every sensor that belongs to no consistent set of P - k sensors is named as false. With
   probability at least 1 - 2a, no sensor is named wrongly and no wrong number of false readings is reported, for all k up to K at once. A set is consistent if the largest misfit of its readings, each
   compared with the others of the set, is not stranger than in the calibration rows. Every second window, K = 1 and 2, a = .05 and .1, faults of part B in 0 to 3 sensors. On 124
   development windows with a = .05 and K = 1, the share of reports with an error was 1.6 to 1.8% (guarantee: at most 10%), and 57% of the false readings were named if one sensor was
   faulty, 93% of those that were off by more than 5 standard deviations. A 95% interval of the share of errors above 2a would contradict the theorem. The same for the laboratory, where
   nothing is guaranteed because the reports come after the calibration.
5. *Remembered readings as further sensors* (`memory.py`). UPT and its rivals answer every report by itself. In the second test and here, calibration rows lie between the reports, and
   on development windows with nine lost sensors the target could be predicted just as well from its own calibration values before and after the report, without any sensor (.90 [.80, 1.02] times the error of the
   matched transformers). The number of columns of the tables is free. Every sensor and the target therefore get one further column, the value that their own readings at other instants
   predict; no network is trained again. Both UPT and the matched transformers are given these columns, and the answers with and without them are averaged. The windows are those of item 1, in both
   orders of time (calibration rows between the reports, and before them). On 48 development windows, the CRPS relative to the matched transformers without memory was, for 0, 3, 6 and 9 lost sensors,
   .99, .95, .90 and .74 for UPT with memory and .97, .95, .90 and .75 for the matched transformers with memory; with the calibration first 1.03, 1.01, .98 and .90, and 1.02, 1.00, .98 and .91.
   Hypothesis: with nine lost sensors and calibration rows between the reports, the memory lowers the error of both by at least a fifth. No difference between the two is expected.

## After the scoring of the twelve networks (parts A to C), 26 December 2026, 14:31 (IST)

The analysis program was started for the first time at 14:16, after the section above had been pushed. (Its heading first said 14:20; the commit is of 14:16.) All results are those of the one run described there: 1,410
windows in 60 groups of network and period. CRPS ratios with the planned 99.55% intervals, P values of the two-sided t test over the groups, and the groups in which UPT is better; the last two columns have the twelve
networks as units (95% intervals).

| comparison | sensors lost or faulty | ratio | P | groups better | networks as units | networks better |
|---|---|---|---|---|---|---|
| A: UPT / two matched transformers, both told | 0 | 0.999 [0.992, 1.006] | 0.7 | 32 of 60 | 1.000 [0.991, 1.009] | 4 of 12 |
| A: UPT / two matched transformers, both told | 3 | 0.993 [0.983, 1.004] | 0.063 | 32 of 60 | 0.996 [0.984, 1.009] | 6 of 12 |
| A: UPT / two matched transformers, both told | 6 | 0.989 [0.976, 1.002] | 0.013 | 36 of 60 | 0.992 [0.976, 1.009] | 8 of 12 |
| A: UPT / two matched transformers, both told | 9 | 0.976 [0.964, 0.989] | 1.2e-6 | 46 of 60 | 0.980 [0.966, 0.994] | 10 of 12 |
| B: UPT, not told / two transformers trained on faults | 1 | 0.982 [0.964, 1.001] | 0.0061 | 37 of 60 | 0.985 [0.960, 1.011] | 6 of 12 |
| B: UPT, not told / two transformers trained on faults | 2 | 0.958 [0.933, 0.982] | 5.8e-6 | 49 of 60 | 0.963 [0.932, 0.996] | 12 of 12 |
| B: UPT, not told / two transformers trained on faults | 3 | 0.934 [0.904, 0.966] | 9.2e-8 | 53 of 60 | 0.944 [0.906, 0.983] | 11 of 12 |
| C: UPT, not told / two matched transformers, told | 0 | 1.011 [1.001, 1.021] | 0.0022 | 18 of 60 | 1.011 [0.998, 1.023] | 3 of 12 |
| C: UPT, not told / two matched transformers, told | 1 | 1.014 [1.003, 1.024] | 2.0e-4 | 16 of 60 | 1.013 [1.001, 1.025] | 2 of 12 |
| C: UPT, not told / two matched transformers, told | 2 | 1.019 [1.008, 1.030] | 3.9e-6 | 11 of 60 | 1.019 [1.007, 1.032] | 1 of 12 |
| C: UPT, not told / two matched transformers, told | 3 | 1.021 [1.009, 1.032] | 1.4e-6 | 11 of 60 | 1.022 [1.008, 1.035] | 1 of 12 |

By the rules above:

* A. UPT is more accurate than the matched transformers with nine lost sensors, also with the networks as units. With 0, 3 and 6 lost sensors the intervals contain one.
* B. UPT, which has never seen a fault, is more accurate than the transformers trained on these faults with two and three faulty sensors, also with the networks as units. With one faulty sensor the interval contains one.
* C. Transformers that are told which readings are false are more accurate than UPT that is not told, by 1.1 to 2.1%. **The limit of 1.02 for the words "as good as told" is not met** (upper ends 1.021, 1.024, 1.030, 1.032). On the 96 development windows the ratios had been 0.991 to 0.998, with upper ends of 1.019, 1.016, 1.019 and 1.024.

CRPS relative to two matched transformers that are told and have no fault (left) and that have no failure (right):

| system | 0 | 1 | 2 | 3 faulty | | announced, system | 0 | 3 | 6 | 9 lost |
|---|---|---|---|---|---|---|---|---|---|---|
| UPT, not told | 1.011 | 1.021 | 1.035 | 1.050 | | UPT | 0.999 | 1.071 | 1.215 | 1.739 |
| UPT, not told, every report judged alone | 1.007 | 1.021 | 1.041 | 1.061 | | writer alone | 1.045 | 1.103 | 1.230 | 1.740 |
| UPT, told | 0.999 | 1.008 | 1.014 | 1.026 | | two matched transformers | 1.000 | 1.078 | 1.228 | 1.781 |
| matched, told | 1.000 | 1.008 | 1.016 | 1.029 | | one matched transformer | 1.009 | 1.088 | 1.238 | 1.791 |
| matched, trained on faults | 1.006 | 1.040 | 1.081 | 1.124 | | one Gaussian model of the window | 1.636 | 1.696 | 1.835 | 2.284 |
| matched, classical detector | 1.034 | 1.056 | 1.089 | 1.124 | | | | | | |
| matched, take all readings as true | 1.000 | 1.153 | 1.336 | 1.488 | | | | | | |

UPT recognizes 73 to 75% of the false readings and distrusts 0.5% of the true ones; the classical detector 61 to 62% and 1.6 to 1.8%.

*Checks* (`check_third.py`, written before the results). A second computation without the functions of `analyze_third.py` gives the same eleven results with the groups and with the networks as units. Without the window with the impossible German water level no ratio changes by more than 0.0001.
With one network left out at a time, the ratios stay within A9 0.973 to 0.982, B2 0.953 to 0.977, B3 0.929 to 0.956, C3 1.016 to 1.028. Permutation tests that flip the signs of whole networks: P = 0.0024 (A, nine lost), 0.0005 and 0.0010 (B, two and three faulty).

### Added after these results had been read, 14:45: a foundation model for tables on the twelve networks

The rivals above are transformers of this project. TabICLv2 (28.5 million weights, package tabicl 2.2.1, default settings) is an openly available foundation model for tables. It has never seen the twelve networks, and UPT has
not either. `tabicl_third.py` runs it on every eighth window (176 windows, all 60 groups) with the reports, lost sensors and faults of parts A to C and of the faults of unseen kinds. This was decided after the results above had been
read and before the scoring of the unseen kinds had started. It is therefore a description and not a planned comparison, and nothing is chosen from its outcome.

* TabICLv2 is used in its strongest form: for every set of readings that a report offers, it receives a new context, the calibration rows with these sensors only. Missing cells of the calibration rows are completed once by one draw from UPT's
  density given the other cells and the target of the row. (By default it would replace missing values by column means, which made it much weaker in the second test.)
* With lost sensors, every eighth report of a window is answered, because each needs a context of its own. With silent faults all 48 reports are answered in three ways: all readings are taken as true, the classical detector drops readings,
  or the false readings are known and left out.
* In a fourth way UPT protects it: UPT draws 16 complete rows per report from its density and its weights of all sets of failed sensors, TabICLv2 answers them, and the answers are averaged (no fault, three faults of the learned kinds and five of
  the unseen kinds).
* Reported are the CRPS ratios of UPT to TabICLv2 on the same reports, and those of the protected to the unprotected TabICLv2, with 95% intervals by the groups and by the networks.
* The program was tried on three development windows. On other development windows, UPT's CRPS had been 18% lower than that of TabICLv2 in this strong form with all sensors and 6% lower with nine lost sensors (`readers.py`).

## After the certified intervals (part D), 26 December 2026, 15:06 (IST)

`certify.py` ran once, from 13:39 to 15:04, on every second window. Of these 708 windows, 595 in all 60 groups have at least 39 complete calibration rows (47.1 on average) and six complete reports. Shares in percent with
95% intervals over the groups; ratios of lengths are geometric means.

| | a = 0.05, guarantee 90% | a = 0.1, guarantee 80% |
|---|---|---|
| **Theorem 6 (a):** target covered under all 2,048 sets of lost sensors at once | 95.9 [94.5, 97.3] | 92.0 [90.1, 94.0] |
| the same for ordinary intervals (one threshold per set) | 58.3 [54.6, 62.0] | 40.6 [36.7, 44.6] |
| average set: certified | 99.5 [99.1, 99.8] | 99.3 [98.8, 99.7] |
| average set: ordinary | 96.3 [95.5, 97.1] | 92.1 [90.8, 93.4] |
| length certified / ordinary, 0 lost sensors | 1.76 [1.68, 1.85] | 1.79 [1.72, 1.86] |
| length certified / ordinary, 3 lost sensors | 1.78 [1.70, 1.87] | 1.82 [1.75, 1.89] |
| length certified / ordinary, 6 lost sensors | 1.81 [1.74, 1.90] | 1.85 [1.78, 1.93] |
| length certified / ordinary, 9 lost sensors | 1.82 [1.75, 1.89] | 1.90 [1.83, 1.98] |
| **Theorem 6 (b):** target covered whatever one silent sensor reports | 96.2 [95.5, 96.9] | 92.1 [91.1, 93.1] |
| target covered whatever two silent sensors report | 96.0 [95.2, 96.9] | 91.9 [90.9, 92.9] |
| length for one silent sensor / ordinary interval of all sensors, no fault | 1.38 [1.33, 1.42] | 1.39 [1.35, 1.43] |
| length for two silent sensors / ordinary interval, no fault | 1.69 [1.61, 1.77] | 1.71 [1.65, 1.78] |
| one artificial fault, interval for one silent sensor: covered | 98.8 [98.4, 99.3] | 97.1 [96.5, 97.8] |
| ordinary interval of all sensors under the most harmful single false reading | 73.7 [69.3, 78.1] | 61.1 [56.7, 65.4] |

Nominal 90% intervals without a certificate, without a fault and under the most harmful single false reading: UPT's density 91.2 [90.2, 92.1] and 57.6 [53.1, 62.2]; matched transformers 91.1 [90.1, 92.2] and 51.8 [47.8, 55.7]; transformers
trained on faults 91.2 [90.1, 92.2] and 66.0 [63.5, 68.4].

* All six intervals lie above the guaranteed share, so the theorem is not contradicted. Networks with few windows scatter: two silent sensors, a = .05, lowest for ozone with 89% of the reports; one silent sensor, lowest for the speed of traffic
  with 94%.
* Under the worst single false reading, the nominal 90% intervals of every system without a certificate cover the target in 52 to 66% of the reports only, also those of the transformers that were trained on faults.
* The intervals are shorter relative to ordinary ones than on the development windows (2.2 to 2.5 for lost sensors, 1.84 and 2.31 for one and two silent sensors).
* `check_third.py` computes the six shares a second time without the functions of `analyze_third.py`, with the same result. The report of Figure 6 was chosen by the rule of `example_certificate.py`: the median length relative to an ordinary interval.

### Added after the results of parts A to D had been read, 15:30: two conditions that the tests leave out (development windows)

`stress.py`, 96 development windows in 87 groups (`dev_third.py`), descriptive, 95% intervals; nothing was chosen from it. (One window has 48 equal calibration targets. The first version of the program divided its scores by a standard deviation of zero;
the scale of all other programs is used now, and only this window was computed again.)

* *Fewer calibration rows* (20, 30 or 40 of the 48). UPT's CRPS relative to its own with 48 rows, for 0, 3, 6 and 9 lost sensors: 40 rows 1.056, 1.050, 1.044, 1.022; 30 rows 1.134, 1.129, 1.117, 1.062; 20 rows 1.319, 1.315, 1.266, 1.166. The matched transformers lose
  about as much: UPT / matched is 0.976 to 0.988 with 40 rows, 0.972 to 0.989 with 30 and 0.964 to 0.989 with 20 (48 rows: 0.973 to 0.991).
* *Sensors that fail during the calibration.* The calibration rows after the failure are false as well. UPT's CRPS is then 1.008 [0.992, 1.024] (one faulty sensor) and 1.048 [1.016, 1.080] (three) times that with a healthy calibration. **Its lead over the transformers
  trained on faults is lost:** 0.997 [0.980, 1.014] and 1.005 [0.984, 1.027] instead of 0.979 [0.955, 1.004] and 0.916 [0.876, 0.956]. The transformers that take all readings as true gain from the false calibration rows, which show them the fault (0.888 and 0.688 times
  their CRPS with a healthy calibration), and are as accurate as UPT (0.980 [0.960, 1.001] and 0.991 [0.970, 1.012]). Transformers that are told, also about the calibration rows, are 4% more accurate than UPT with three faulty sensors.

## After the unseen kinds of faults (item 3), 26 December 2026, 16:52 (IST)

`unseen.py` ran once, from 15:04 to 16:50, on every second window of the twelve networks (four processes, at the lowest priority of the machine). Its scores were first read after the last network was complete.

**The hypothesis holds for the estimate:** with five faulty sensors of kinds that no network has seen, UPT's CRPS is 0.792 times that of the transformers trained on five other kinds, 20.8% lower. The 95% interval, 0.751 to 0.834, also contains reductions of less than a fifth. UPT is more accurate on
all twelve networks. Counting only the reports that carry a false reading, its CRPS is 26.7% lower [21.5, 31.5]. With one and three faulty sensors the reductions are 2.7% and 7.7%.

708 windows in 60 groups. CRPS of UPT, not told, divided by that of the other system, 95% intervals with the groups and with the networks as units, and the networks (of 12) on which UPT is better.

| all reports: UPT divided by | 1 faulty | 3 faulty | 5 faulty | networks, 1 | networks, 3 | networks, 5 |
|---|---|---|---|---|---|---|
| matched, take all readings as true | 0.816 [0.765, 0.871] | 0.641 [0.582, 0.706] | 0.473 [0.407, 0.550] | 0.844 [0.753, 0.947], 11 | 0.692 [0.574, 0.835], 12 | 0.531 [0.398, 0.707], 12 |
| matched, trained on the five other kinds | 0.973 [0.962, 0.985] | 0.923 [0.904, 0.943] | 0.792 [0.751, 0.834] | 0.978 [0.957, 1.000], 10 | 0.935 [0.901, 0.972], 11 | 0.821 [0.752, 0.896], 12 |
| matched, classical detector | 0.963 [0.951, 0.975] | 0.922 [0.903, 0.941] | 0.753 [0.697, 0.813] | 0.970 [0.952, 0.988], 11 | 0.935 [0.908, 0.962], 11 | 0.792 [0.703, 0.891], 12 |
| matched, told | 1.011 [1.005, 1.018] | 1.027 [1.017, 1.038] | 1.072 [1.056, 1.088] | 1.013 [1.004, 1.023], 2 | 1.031 [1.016, 1.046], 1 | 1.076 [1.055, 1.097], 0 |
| matched, weights of a Gaussian model | 0.971 [0.961, 0.981] | 0.950 [0.935, 0.965] | 0.875 [0.827, 0.925] | 0.978 [0.962, 0.994], 10 | 0.961 [0.938, 0.984], 10 | 0.902 [0.840, 0.968], 11 |
| matched, UPT's weights | 0.999 [0.994, 1.005] | 0.997 [0.991, 1.002] | 0.993 [0.988, 0.999] | 1.001 [0.995, 1.008], 4 | 0.999 [0.992, 1.007], 5 | 0.997 [0.988, 1.006], 5 |
| UPT, every report judged alone | 1.000 [0.996, 1.003] | 0.982 [0.975, 0.990] | 0.896 [0.872, 0.920] | 1.000 [0.996, 1.004], 7 | 0.983 [0.976, 0.989], 11 | 0.898 [0.860, 0.938], 12 |
| UPT, takes all readings as true | 0.913 [0.885, 0.942] | 0.781 [0.742, 0.823] | 0.586 [0.533, 0.646] | 0.930 [0.879, 0.984], 11 | 0.812 [0.734, 0.897], 12 | 0.627 [0.531, 0.739], 12 |
| UPT, told | 1.015 [1.011, 1.020] | 1.029 [1.020, 1.039] | 1.080 [1.064, 1.097] | 1.015 [1.008, 1.021], 0 | 1.031 [1.021, 1.041], 0 | 1.081 [1.058, 1.103], 0 |

| reports with a false reading: UPT divided by | 1 faulty | 3 faulty | 5 faulty | networks, 1 | networks, 3 | networks, 5 |
|---|---|---|---|---|---|---|
| matched, take all readings as true | 0.727 [0.663, 0.796] | 0.578 [0.518, 0.645] | 0.430 [0.369, 0.502] | 0.766 [0.651, 0.902], 12 | 0.635 [0.509, 0.792], 12 | 0.489 [0.361, 0.663], 12 |
| matched, trained on the five other kinds | 0.951 [0.932, 0.971] | 0.897 [0.870, 0.924] | 0.733 [0.685, 0.785] | 0.960 [0.927, 0.993], 10 | 0.913 [0.871, 0.957], 11 | 0.770 [0.687, 0.862], 12 |
| matched, classical detector | 0.947 [0.928, 0.966] | 0.899 [0.869, 0.931] | 0.676 [0.614, 0.744] | 0.953 [0.929, 0.979], 12 | 0.915 [0.883, 0.948], 11 | 0.722 [0.618, 0.844], 12 |
| matched, told | 1.021 [1.010, 1.032] | 1.037 [1.021, 1.053] | 1.128 [1.090, 1.168] | 1.023 [1.009, 1.037], 1 | 1.039 [1.019, 1.059], 0 | 1.132 [1.078, 1.190], 0 |
| matched, weights of a Gaussian model | 0.958 [0.942, 0.974] | 0.936 [0.915, 0.957] | 0.841 [0.791, 0.894] | 0.965 [0.942, 0.988], 11 | 0.949 [0.923, 0.977], 10 | 0.874 [0.802, 0.953], 11 |
| matched, UPT's weights | 0.999 [0.991, 1.006] | 0.994 [0.986, 1.003] | 0.990 [0.982, 0.998] | 1.000 [0.991, 1.009], 6 | 0.997 [0.987, 1.007], 5 | 0.994 [0.984, 1.005], 6 |
| UPT, every report judged alone | 0.999 [0.993, 1.004] | 0.974 [0.963, 0.984] | 0.856 [0.827, 0.887] | 1.000 [0.993, 1.007], 6 | 0.974 [0.967, 0.981], 12 | 0.860 [0.810, 0.912], 12 |
| UPT, takes all readings as true | 0.853 [0.809, 0.898] | 0.722 [0.676, 0.772] | 0.532 [0.478, 0.591] | 0.881 [0.801, 0.969], 11 | 0.760 [0.667, 0.866], 12 | 0.574 [0.474, 0.695], 12 |
| UPT, told | 1.024 [1.015, 1.032] | 1.037 [1.023, 1.051] | 1.137 [1.098, 1.178] | 1.024 [1.013, 1.036], 0 | 1.038 [1.023, 1.054], 0 | 1.136 [1.078, 1.197], 0 |

| kind (all reports, 1 / 3 / 5 faulty) | UPT / trained | UPT / detector | UPT / told | UPT / trusting |
|---|---|---|---|---|
| delay | 1.00 / 0.92 / 0.83 | 0.98 / 0.91 / 0.75 | 1.03 / 1.07 / 1.18 | 0.98 / 0.80 / 0.73 |
| exchange | 0.98 / 0.97 / 0.93 | 0.95 / 0.93 / 0.88 | 1.02 / 1.03 / 1.12 | 0.91 / 0.89 / 0.81 |
| gain | 0.97 / 0.92 / 0.91 | 0.94 / 0.93 / 0.82 | 0.99 / 1.00 / 1.06 | 0.92 / 0.80 / 0.72 |
| growth | 0.94 / 0.85 / 0.72 | 0.97 / 0.92 / 0.86 | 1.02 / 1.01 / 1.00 | 0.69 / 0.37 / 0.28 |
| common | 0.94 / 0.87 / 0.65 | 0.94 / 0.86 / 0.52 | 1.02 / 1.02 / 1.12 | 0.75 / 0.60 / 0.53 |
| code | 0.95 / 0.87 / 0.76 | 0.98 / 0.96 / 0.83 | 1.00 / 1.00 / 1.01 | 0.69 / 0.49 / 0.30 |

Recognized false readings and false alarms in percent for 1, 3 and 5 faulty sensors: UPT 66 and 0.5, 67 and 0.5, 65 and 0.6; UPT, every report alone 53 and 0.3, 52 and 0.3, 45 and 0.4; classical detector 51 and 1.6, 52 and 2.1, 49 and 3.9.

* UPT has learned neither these six nor the five other kinds. The transformers trained on the five other kinds are 1.0, 0.1 and 4.9% more accurate than those with the classical detector.
* Told which readings are false, the matched transformers are 1.1, 2.7 and 7.2% more accurate than UPT that is not told. Delayed and exchanged readings are true readings of another time or place; they are the hardest to recognize.

### Planned after the results of parts A to D and of item 3 had been read, 26 December 2026, 17:13 (IST): sensors that fail while the calibration is still running

*Why.* The stress check above shows a condition under which UPT's lead over the transformers trained on faults is lost: sensors that fail already during the calibration. The silent mode takes the readings of the calibration rows as true.
A density that was written from a table with false readings finds its own false readings normal.

6. *The silent mode over the whole window* (`stream.py`, scored by `stream_third.py`). A calibration row is a report whose target is known, so the same rule of Bayes can judge its readings. No network is trained again.
   * *Forward.* The calibration rows are read in the order of time. The density is written from the trusted readings of the rows before; it gives the probability density of every reading given the other trusted readings of its row and the target. This is compared with the
     density of false readings (Cauchy, scale 2), and the two are weighed with a two-state Markov chain per sensor. A reading that is more probably false is not used later. The first eight rows are taken as true.
   * *Smoothing.* The density is written twelve times, each time without every twelfth row, and judges the rows left out. The chain of every sensor uses the rows before and after. This is repeated until no reading changes sides, five times at most.
   * *Reports.* The density is written from the trusted readings of all calibration rows. The exact filter over the 2,048 sets of failed sensors runs through calibration rows and reports in the order of time. The reports are then answered as in the silent mode.
   * *Chosen numbers:* chance of a failure .02 and of a recovery .05 from one calibration row to the next (half of it from one row or report to the next), .05 for a failure before the first row; a sensor with fewer than six trusted readings is not used.

   *A stronger rival.* The transformers of part B have learned false reports, but no false calibration readings. Two further matched transformers therefore learn exactly the situation of this test (`train.py --failing`; `runs/w_plain_s1`, `runs/w_plain_s2`): 3,000 further steps from the final
   networks with failures of the five known kinds in 0 to 5 sensors that begin at any instant of the window, in calibration rows and reports. Number of steps, batch size and learning rate are those of the transformers of part B.

   *What was seen before this plan was written.* The method was developed on 48 windows of the four development networks (12 each). There, UPT's CRPS relative to that of the transformers of part B was 1.012 [0.989, 1.035] without a fault and 0.985 [0.954, 1.017], 0.959 [0.924, 0.996] and 0.950 [0.913, 0.989] with 1, 3 and 5 faulty sensors, that of the earlier silent mode 1.010, 1.006, 1.005 and 1.021 (first version of the program, in which
   the calibration could only lower the trust in a sensor). It was then frozen and checked
   on the 96 windows of the stress check, which had not been used for any choice (24 per network; mean of the log ratios, cut at .4, with two standard errors). The stronger rival was trained after that and scored once on these windows:

   | | no fault | 1 of 11 | 3 of 11 | 5 of 11 | 3 of 11, unseen kinds | 5 of 11, unseen kinds |
   |---|---|---|---|---|---|---|
   | UPT, new mode / transformers trained on this situation | 1.008 [0.992, 1.023] | 0.996 [0.975, 1.018] | 0.977 [0.954, 1.000] | 0.971 [0.946, 0.997] | 0.975 [0.951, 1.000] | 0.966 [0.936, 0.996] |
   | UPT, new mode / transformers of part B, trained on faults in the reports | 0.996 [0.981, 1.011] | 0.986 [0.964, 1.009] | 0.957 [0.932, 0.982] | 0.956 [0.930, 0.983] | 0.959 [0.936, 0.983] | 0.953 [0.925, 0.982] |
   | transformers trained on this situation / those of part B | 0.988 [0.975, 1.002] | 0.990 [0.976, 1.004] | 0.978 [0.964, 0.993] | 0.984 [0.968, 1.001] | 0.980 [0.965, 0.994] | 0.986 [0.970, 1.003] |
   | UPT, earlier silent mode / transformers trained on this situation | 1.015 [0.998, 1.033] | 1.008 [0.990, 1.026] | 1.031 [1.010, 1.053] | 1.036 [1.011, 1.061] | 1.027 [1.006, 1.047] | 1.016 [0.997, 1.035] |
   | UPT, earlier silent mode / transformers of part B | 1.004 [0.987, 1.020] | 0.998 [0.980, 1.016] | 1.009 [0.987, 1.031] | 1.020 [0.998, 1.044] | 1.006 [0.987, 1.025] | 1.002 [0.986, 1.019] |
   | UPT, new mode / earlier silent mode | 0.992 [0.984, 1.001] | 0.989 [0.973, 1.005] | 0.949 [0.929, 0.971] | 0.937 [0.913, 0.962] | 0.956 [0.933, 0.979] | 0.951 [0.924, 0.980] |
   | UPT, new mode / UPT that is told | 0.999 [0.993, 1.005] | 1.006 [0.996, 1.016] | 1.013 [0.998, 1.028] | 1.033 [1.012, 1.054] | 0.994 [0.977, 1.011] | 1.017 [0.987, 1.047] |
   | UPT, new mode / matched transformers that take all readings as true | 0.989 [0.974, 1.003] | 0.972 [0.950, 0.993] | 0.944 [0.919, 0.970] | 0.938 [0.911, 0.966] | 0.955 [0.930, 0.980] | 0.942 [0.914, 0.970] |
   | UPT, new mode / matched transformers that are told | 0.989 [0.974, 1.003] | 0.996 [0.978, 1.015] | 0.999 [0.978, 1.020] | 1.036 [1.013, 1.059] | 0.992 [0.969, 1.015] | 1.016 [0.988, 1.045] |
   | UPT, new mode / matched transformers with the classical detector | 0.960 [0.936, 0.984] | 0.952 [0.925, 0.980] | 0.937 [0.908, 0.967] | 0.921 [0.891, 0.951] | 0.933 [0.906, 0.960] | 0.919 [0.888, 0.951] |
   | transformers of part B with the calibration that UPT trusts / without | 0.998 [0.993, 1.004] | 1.002 [0.989, 1.016] | 0.984 [0.965, 1.004] | 0.988 [0.969, 1.008] | 0.990 [0.966, 1.014] | 0.979 [0.951, 1.008] |
   | matched transformers protected by UPT / not protected | 0.996 [0.991, 1.002] | 0.983 [0.968, 0.998] | 0.954 [0.933, 0.975] | 0.955 [0.930, 0.982] | 0.957 [0.933, 0.981] | 0.958 [0.930, 0.988] |

   Everything here was planned after parts A to D had been read, and the windows of the twelve networks have been used for those parts. This is therefore not an independent fourth test. No window of the twelve networks has been scored under this condition before this plan was
   pushed; the scoring program was tried on development windows only.

   *Test.* Every second window of the twelve networks, such that all targets take their turn (all 60 groups). Calibration rows and reports lie between each other in time, as they were drawn. Every faulty sensor fails at an instant drawn uniformly from the 96 instants of the window and is
   false from then on, in calibration rows and reports. Conditions: no fault; 1, 3 and 5 of the eleven sensors with the five kinds of part B (a drift is halved per step, because there are twice as many steps); 3 and 5 sensors with the six kinds of `unseen.py`, which no network has learned.
   Systems: UPT with the new mode; UPT with the silent mode of the third test; UPT and the matched transformers that are told which readings are false, also in the calibration rows; the transformers trained on this situation; the matched transformers that take all readings as true, that were
   trained on faults in the reports, or that use the classical detector; and both kinds of transformers with the calibration that UPT trusts.

   *Primary comparisons:* UPT with the new mode against the transformers trained on this situation, for 1, 3 and 5 faulty sensors of the known kinds and for 3 and 5 of the unseen kinds. Ratio of the CRPS, geometric mean over the 60 groups, t intervals at the level 1 - .05/5. "More accurate" is said only
   if the whole interval lies below one.

   *Hypotheses:* (a) UPT is more accurate with three and five faulty sensors, of the known and of the unseen kinds. With one faulty sensor the expected lead is below 1%, and the interval may contain one. (b) Without a fault, the new mode costs nothing: the upper end of the 95% interval of its CRPS
   relative to the earlier silent mode is at most 1.01. (c) The new mode is more accurate than the earlier one with three and five faulty sensors (95% intervals). If (a) fails, the paper says so.

   *A statement that goes with it.* Let Q_t be joint densities that may depend on everything that arrived before row t, and let pi be a prior on the histories of false readings. The mixture over all histories loses at most log 1 / pi(h) nats more than the one who knows the history h and uses the same densities. The price of
   not knowing which readings are false is thus paid once per stream and not once per report. It covers the forward pass with the exact filter, not the smoothing, which uses later rows. `theory/stream.py` checks it against the sum over all histories and measures the price on development windows.

7. *Certified intervals although a sensor fails during the calibration* (`certify_failing.py`). The certificate of part D needs a calibration without false readings, because its densities are written from all columns. Here every set S of ten of the eleven sensors has densities of its own, written from its columns and the
   target only. If all false readings come from one sensor, one of these sets holds none of them. Its leave-one-out interval depends on exchangeable rows only and covers the target with probability at least 1 - 2 alpha. So does the union of the eleven intervals, whatever this sensor reports in calibration rows and
   reports, and nobody has to know which one it is (for up to k sensors: all sets of P - k). *Test:* every fourth window of the twelve networks with at least 39 complete calibration rows, six reports each, k = 1, alpha = .05 and .1. Conditions: no fault; one sensor that fails at a random instant of the window (the
   five known kinds); an impostor, which repeats the target in all calibration rows and is wrong by .1 to 3 standard deviations in the reports. *Primary:* the share of covered targets, which has to be at least 90% (alpha = .05) and 80% (alpha = .1) in all three conditions; the statement would be contradicted if a 95%
   interval lay below. Reported next to it: the ordinary leave-one-out interval, the certificate of part D (without a guarantee here), the central 90% intervals of the systems of item 6, and the length relative to the ordinary interval without a fault. *Seen before:* 19 development windows (114 reports). The union of the eleven intervals covered 98, 99 and 98% of the targets without a fault, with a fault and with an impostor (alpha = .05; 95% each for alpha = .1), at 1.6, 1.7 and 1.4 times the ordinary length. With an impostor the ordinary interval covered 52%, the central 90%
   intervals of the transformers that take all readings as true 29%, of those of part B 53%, of UPT with the new mode 67%.

### Added on 26 December 2026, 17:26 (IST), while item 6 was being scored and before any of its scores had been read

8. *Real sensors that fail while the calibration is still running* (`lab_stream.py`). The faults of item 6 are put in by a program. In the laboratory of part E the batteries of 54 sensors really ran down, most of them between 17 and 21 March 2004. Here the systems of item 6 are calibrated anew for
   every day from 12 to 21 March, from 48 half hours of the three days before it. Batteries that were already failing are therefore in the calibration rows, with readings of up to 122 degrees, and nothing is removed. Targets, inputs and the voltage as an independent witness are those of part E. A calibration row or a report
   is used if the target was read with at least 2.4 volts. 384 windows from 12 to 21 March; 156 of them have at least one false calibration reading (voltage below 2.4 and more than five degrees off the median of the healthy sensors), 74 of these lie on 18 to 21 March, the days with most false reports. As a control: the 100 windows of 8 and 9 March,
   before the batteries ran down.

   *Primary comparisons:* UPT with the mode of item 6 against the transformers trained on this situation and against those of part B, over the windows with at least one false calibration reading. Mean CRPS in degrees over all reports of a target, ratio, geometric mean over the targets, t intervals at the level 1 - .05/2.
   *Hypotheses:* (a) UPT is more accurate than both. (b) On the control days the mode costs nothing: the upper end of the 95% interval of its CRPS relative to the earlier silent mode is at most 1.02. No gain over the earlier silent mode is expected here: readings that are off by dozens of degrees form a state of their own in
   the density, and the density already knows that this state says nothing about the target.

   *Seen before.* The laboratory was used in part E with a calibration on healthy days; its reports from 10 to 21 March have been scored there. No window with failures in the calibration has been scored. The program was tried on five control windows of 8 March and on 5 March (calibration from 2 to 4 March) with all batteries healthy,
   once as recorded (50 windows; UPT / transformers trained on this situation 1.02 [1.00, 1.05], new / earlier mode 1.003 [0.999, 1.007]) and once with two inputs that climb to 122 degrees within 6 to 36 hours (50 windows; UPT / transformers trained on this situation 0.56 [0.43, 0.74], / those of part B 0.87 [0.78, 0.97], new / earlier
   mode 1.00 [0.96, 1.03]). Nothing was changed afterwards.

### Outcome of item 8 (laboratory), 26 December 2026, 17:54 (IST)

All 484 windows were scored once, from 17:27 to 17:53. The summary program computed 95% intervals only; the level 1 - .05/2 of the two primary comparisons was added to it while the scoring was running and before a score had been read.

*Primary comparisons*, 156 windows with at least one false calibration reading, 40 targets, 5,368 reports: UPT / transformers trained on this situation 0.866 [0.774, 0.969], UPT / those of part B 0.894 [0.837, 0.955] (97.5% intervals). **Hypothesis (a) is met.**
**Hypothesis (b) is not met.** On the control days the new mode's CRPS relative to the earlier silent mode is 1.013 [0.968, 1.060]; the upper end is above 1.02.

*What was not expected.* On the control days, before any battery ran down, UPT is less accurate than the transformers trained on this situation (1.084 [1.033, 1.137]), than UPT that is told which readings are false (1.083 [1.020, 1.149]) and than the matched transformers that take all readings as true (1.072 [1.022, 1.126]). The earlier
silent mode has the same weakness (1.070 [1.017, 1.126] relative to the transformers trained on this situation). In these two days UPT called 5.1% (8 March) and 3.6% (9 March) of the readings in the reports false, although the voltages were good; the calibration for 8 March comes from a Friday and a weekend.
True readings under conditions that the calibration does not contain are thus partly taken for false ones. In part E, with a calibration from 5 to 9 March for the days after it, this did not show.

| CRPS in degrees, mean over the targets | targets, windows, reports | UPT, new mode | UPT, earlier mode | UPT, told | trust all | trained, part B | trained on this situation | pair, told | detector | pair with UPT's weights | trained, part B, with UPT's calibration |
|---|---|---|---|---|---|---|---|---|---|---|---|
| control, 8 and 9 March | 50, 100, 4,706 | 0.236 | 0.232 | 0.211 | 0.213 | 0.230 | 0.210 | 0.216 | 0.285 | 0.238 | 0.238 |
| from 12 March, no false calibration reading | 46, 228, 9,404 | 0.242 | 0.240 | 0.229 | 0.259 | 0.259 | 0.254 | 0.242 | 0.295 | 0.254 | 0.260 |
| from 12 March, false calibration readings | 40, 156, 5,368 | 0.248 | 0.247 | 0.264 | 0.325 | 0.277 | 0.288 | 0.275 | 0.331 | 0.256 | 0.312 |
| of these, reports without a false reading | 25, 156, 2,842 | 0.230 | 0.227 | 0.234 | 0.236 | 0.231 | 0.233 | 0.241 | 0.253 | 0.241 | 0.233 |
| of these, reports with a false reading | 40, 156, 2,526 | 0.265 | 0.274 | 0.302 | 0.369 | 0.327 | 0.333 | 0.319 | 0.430 | 0.275 | 0.382 |
| all windows from 12 March | 46, 384, 14,772 | 0.249 | 0.246 | 0.246 | 0.279 | 0.267 | 0.265 | 0.260 | 0.311 | 0.261 | 0.278 |

| UPT, new mode, divided by (95% intervals) | UPT, earlier mode | UPT, told | trust all | trained, part B | trained on this situation | detector |
|---|---|---|---|---|---|---|
| control, 8 and 9 March | 1.013 [0.968, 1.060] | 1.083 [1.020, 1.149] | 1.072 [1.022, 1.126] | 1.004 [0.955, 1.056] | 1.084 [1.033, 1.137] | 0.814 [0.758, 0.874] |
| from 12 March, no false calibration reading | 1.011 [0.992, 1.031] | 1.050 [0.998, 1.105] | 0.924 [0.845, 1.011] | 0.920 [0.864, 0.980] | 0.937 [0.872, 1.006] | 0.807 [0.746, 0.873] |
| from 12 March, false calibration readings | 1.008 [0.980, 1.036] | 0.920 [0.833, 1.016] | 0.812 [0.713, 0.926] | 0.894 [0.844, 0.947] | 0.866 [0.786, 0.955] | 0.786 [0.715, 0.864] |
| of these, one input | 1.033 [0.999, 1.068] | 0.958 [0.870, 1.054] | 0.873 [0.760, 1.001] | 0.934 [0.877, 0.995] | 0.905 [0.812, 1.009] | 0.860 [0.801, 0.922] |
| of these, two inputs (24 windows) | 0.985 [0.928, 1.046] | 0.936 [0.783, 1.118] | 0.694 [0.515, 0.937] | 0.920 [0.782, 1.081] | 0.814 [0.672, 0.986] | 0.691 [0.533, 0.896] |
| of these, three or more (9 windows) | 0.987 [0.874, 1.114] | 0.518 [0.202, 1.328] | 0.524 [0.278, 0.986] | 0.628 [0.517, 0.763] | 0.531 [0.278, 1.015] | 0.601 [0.374, 0.967] |
| all windows from 12 March | 1.015 [0.997, 1.033] | 1.008 [0.961, 1.057] | 0.906 [0.841, 0.976] | 0.928 [0.886, 0.971] | 0.936 [0.888, 0.987] | 0.802 [0.754, 0.853] |

As planned, no gain of the new over the earlier silent mode is seen here. From 12 March, UPT did not use 60% of the false calibration readings and 1.7% of the true ones; it recognized 89% of the false readings in the reports and called 3.6% of the true ones false (earlier mode 60% and 1.8%).
The central 90% intervals contained 88% of the targets (UPT), 88% (transformers trained on this situation), 85% (those of part B).

### Outcome of item 5 (memory), calibration rows between the reports, 26 December 2026, 18:00 (IST)

354 windows in 60 groups; ratios of the CRPS with 95% intervals over the groups; the last column gives the ratio with the twelve networks as units and the number of networks in which the first system is more accurate.

| ratio | 0 lost | 3 lost | 6 lost | 9 lost | networks as units, 9 lost |
|---|---|---|---|---|---|
| UPT / matched | 0.997 [0.988, 1.005] | 0.991 [0.982, 1.001] | 0.988 [0.977, 0.999] | 0.969 [0.955, 0.984] | 0.975 [0.953, 0.997], 10 |
| UPT with memory / matched | 0.957 [0.944, 0.970] | 0.925 [0.910, 0.940] | 0.866 [0.845, 0.887] | 0.694 [0.662, 0.727] | 0.715 [0.652, 0.785], 12 |
| matched with memory / matched | 0.952 [0.943, 0.962] | 0.922 [0.910, 0.934] | 0.863 [0.845, 0.881] | 0.700 [0.672, 0.729] | 0.720 [0.663, 0.782], 12 |
| UPT, memory columns always used / matched | 0.977 [0.958, 0.997] | 0.936 [0.914, 0.959] | 0.852 [0.822, 0.884] | 0.616 [0.573, 0.663] | 0.646 [0.557, 0.749], 11 |
| matched, memory columns always used / matched | 0.961 [0.944, 0.978] | 0.915 [0.895, 0.935] | 0.831 [0.803, 0.860] | 0.599 [0.556, 0.645] | 0.629 [0.544, 0.728], 11 |
| target interpolated in time, no sensor / matched | 1.136 [1.077, 1.198] | 1.050 [0.998, 1.103] | 0.913 [0.864, 0.964] | 0.616 [0.568, 0.668] | 0.641 [0.542, 0.757], 11 |
| UPT with memory / matched with memory | 1.005 [0.997, 1.012] | 1.004 [0.995, 1.012] | 1.004 [0.994, 1.014] | 0.991 [0.980, 1.002] | 0.994 [0.975, 1.013], 7 |
| UPT with memory / UPT | 0.960 [0.950, 0.970] | 0.933 [0.921, 0.946] | 0.876 [0.858, 0.894] | 0.716 [0.689, 0.743] | 0.734 [0.678, 0.794], 12 |
| UPT, memory columns always used / matched, memory columns always used | 1.017 [1.008, 1.027] | 1.024 [1.013, 1.035] | 1.026 [1.014, 1.037] | 1.029 [1.015, 1.042] | 1.027 [1.010, 1.045], 1 |
| UPT with memory / target interpolated in time, no sensor | 0.842 [0.801, 0.886] | 0.881 [0.841, 0.923] | 0.948 [0.907, 0.991] | 1.126 [1.077, 1.177] | 1.117 [1.021, 1.221], 3 |
| matched / target interpolated in time, no sensor | 0.880 [0.835, 0.928] | 0.953 [0.906, 1.002] | 1.096 [1.038, 1.157] | 1.623 [1.496, 1.760] | 1.561 [1.321, 1.845], 1 |
| matched with memory / target interpolated in time, no sensor | 0.838 [0.797, 0.882] | 0.878 [0.839, 0.919] | 0.945 [0.905, 0.987] | 1.136 [1.084, 1.191] | 1.124 [1.023, 1.235], 3 |

Coverage of central 90% intervals in percent for 0, 3, 6, 9 lost sensors: UPT 92, 92, 93, 93; matched 91, 91, 91, 90; UPT with memory 94, 94, 94, 95; matched with memory 94, 94, 95, 96; UPT, memory columns always used 93, 93, 93, 92; matched, memory columns always used 94, 94, 94, 94; target interpolated in time, no sensor 92, 92, 92, 92.

*Hypotheses.* Both are met. With nine lost sensors the memory lowers the error of UPT by 28% [26, 31] and that of the matched transformers by 30% [27, 33], and no difference between the two is seen. *Limits.* The gain comes from the calibration values of the target before and after the report. With nine lost sensors
these values alone, interpolated in time without any sensor, predict better than both systems with memory (UPT with memory / interpolation 1.126 [1.077, 1.177]); with up to six lost sensors the systems with memory are better. If the memory columns are always used and not averaged with the answers without them, both are as good as the interpolation
with nine lost sensors, and the matched transformers are 1.7 to 2.9% more accurate than UPT. The condition with the calibration first follows below.

### Planned after the outcome of item 8 had been read, 26 December 2026, 20:59 (IST), before any of the scores described here existed: calibration first, changing conditions, failures at any time

9. *The silent mode when conditions change* (`groups.py`, scored by `groups_third.py`). Hypothesis (b) of item 8 was not met: on healthy days whose conditions the calibration does not contain, UPT called true readings false and was about 8% less
   accurate than the transformers trained on this situation. The same was then seen on development windows in which the calibration comes first and the reports follow: after a flood or a storm, the silent mode of items 6 and 8 did not use about a third of the true readings.
   Nothing in parts A to E and in items 1 to 8 is changed because of this; their results stay as they are.

   *What is new.*
   * *The hidden state* has two parts now. The conditions are those of the calibration, or they have changed. Every sensor moves with the main group (A), has parted from it although its reading is true (B), or is false (F). Under the conditions of the
     calibration, the probability of a report is Q(x_A) Q(x_B) u(x_F). When conditions have changed, the relation between the sensors is looser (Q with independent noise of one calibration standard deviation on every sensor and on the target), and a true reading that has parted
     can lie anywhere (normal density with a standard deviation of 8). The sum over all 2 * 3^11 = 354,294 states is exact in every row and report. `theory/groups.py` checks it against the sum over all histories. Of the sets of trusted calibration readings that the iteration passes through, the one with the largest
     probability of the calibration is taken.
   * *The two networks of UPT* were trained for 1,000 further steps on windows whose calibration comes first (`train.py --later`, the recipe of item 10 of the second test). They have still never seen a false reading. The networks before and after these steps are averaged weight by weight (`average.py`, 30% before and 70% after),
     so the size does not change.

   *The opponent.* The two transformers of item 6 were trained on failures that begin at any instant, with calibration rows and reports mixed in time. For this test they are trained for 1,000 further steps on exactly its situation: the calibration first, silent failures of the five known
   kinds from any instant on (`train.py --failing --later`). Number of steps, batch size and learning rate are those of UPT's networks, and the weights are averaged in the same way. All four trainings were started before this plan was written and are still running; no window of the tests below is used in any of them.

   *Test data.*
   * (A) *Twelve networks:* 353 windows in 60 groups, namely every second one of the windows that part D and items 1 and 3 to 7 do not use. All windows of the twelve networks were scored in parts A to C, but with calibration rows and reports mixed in time. Here the 96 instants of a window are put
     in the order of time; the first 48 are the calibration, the last 48 the reports. Every faulty sensor fails at a random instant of the window and is false from then on, in calibration rows and reports. Three conditions: no failure, three failures of the five known kinds, five failures of the six kinds of item 3, which
     no network has seen.
   * (B) *Laboratory, relative humidity:* the sensors of the laboratory also sent the relative humidity, which none of the tests has used. The rules for days, targets, inputs and calibration rows are those of item 8. A true reading and its witness are again given by the voltage of the battery; a false reading is one with less
     than 2.4 volts that is more than ten percentage points off the median of the healthy sensors (2% of the healthy readings before 10 March are further off; with the five degrees of the temperature it was 3%). 2 to 9 March: the batteries are healthy (400 windows). 12 to 21 March: the batteries run down (384 windows, 102 of them with at least one false calibration reading, 31 targets). *Limit:* sensors and days are those of item 8, only the quantity is new.

   *Primary comparisons:* UPT against the opponent, ratio of the CRPS, geometric mean over the groups (networks: 60 groups; laboratory: targets), t intervals at the level 1 - .05/5.
   P1: networks, no failure, the upper end is at most 1.02. P2: networks, three known failures, the interval lies below one. P3: networks, five unknown failures, the interval lies below one. P4: humidity, healthy days, the upper end is at most 1.02. P5: humidity, windows with false calibration readings, the interval lies below one.

   *Secondary, 95% intervals:* UPT against the opponent without averaged weights, the transformers of item 6, those of part B, the matched transformers that take all readings as true, the detector, UPT that is told which readings are false, and UPT with the silent mode of item 6 (this shows whether the repair helps on healthy days and what it
   costs with failures); the opponent against the transformers of item 6 (this shows whether it is really the stronger opponent); 8 and 9 March alone; days and networks as units; coverage of the central 90% intervals; the shares of false readings that are recognized and of true readings that are not used.
   Whatever comes out is reported here and in the paper. If P1 or P4 fails, the weakness of item 8 is not repaired, and the paper says so.

   *Seen before.* Only development windows were used: days before 10 September 2026 of the four networks usgs_ny, usgs_wa, dwd_p and aurn_pm25, and the temperatures of the laboratory from 2 to 7 March. The constants of `groups.py` and the share of the averaged weights were set there with stand-ins for UPT's two networks, which
   were trained in the same way but without the four networks. The transformers of item 6 have seen these four networks in training, so the comparison with them favours the transformers.
   The final design was scored on 72 windows with the calibration first that had not been used for any choice (24 per condition). For no failure, three known and five unknown failures, UPT's CRPS divided by that of the transformers of item 6 was .876, .796 and .842 (means of the four networks, geometric mean of their ratios), and 1.00, .96 and 1.09 divided by that of the
   same UPT when it is told every failure. The networks differ: over all conditions the ratios to the transformers of item 6 were .92, .68, .80 and .98. UPT called about 4% of the true readings false, and 1% in the calibration rows. With averaged weights, scored on 36 of these windows, the ratios to the transformers of item 6 were .828, .865 and .854; compared with the weights at the end of the training,
   nothing changed there (1.004, 1.014 and .998). In the laboratory (28 further healthy windows, temperature) the averaged weights were 2% better (.980 [.954, 1.006]). There, the longer training had made all networks somewhat worse (UPT that is told 1.06 [1.03, 1.09], its reader alone 1.05 [1.01, 1.10], 56 windows), and UPT stayed 7% behind the transformers of item 6 (1.073 [1.003, 1.149]); about 4% of this
   come from the smaller training set of the stand-ins (UPT that is told, before the longer training: 1.042 [1.017, 1.068], 60 windows). The final networks, UPT's as well as the opponent's, have not been scored on any window before this plan was pushed. The humidity readings have been put into a table and the windows have been counted, nothing more.

   *Correction of this plan, 26 December 2026, 21:20 (IST), before any of its scores existed.* When the program was read once more, a rule of the third test turned out to be missing: a window is left out if its target shows fewer than five different values in the calibration
   rows (parts A to D and item 1). Without this rule, errors are divided by a standard deviation of almost zero; the level of one English river did not change at all in the first 48 instants. The rule is now applied (`chosen` in `groups_third.py`). It removes 7 of the 353 windows (four of de_level, one each of ca_flow,
   gb_level and at_humid) and leaves 346 windows in the same 60 groups. In the laboratory every target shows at least 35 different values, so nothing changes there. Only the readings of the windows were looked at for this; no window has been scored. `check_operation.py` (pushed at 21:13) computes the primary comparisons a second time
   and also gives every window the same weight, because a window with a quiet calibration otherwise has a large weight in its group. This second number is a check, not a primary result.

### Outcome of item 6 (sensors that fail during the calibration, twelve networks), 26 December 2026, 22:23 (IST)

All 708 windows in 60 groups were scored once, after the plan had been published at 17:14; the last window was finished at 22:08. **Hypotheses (a), (b) and (c) are not met.**

* (a) UPT with the new mode is less accurate than the transformers trained on this situation, under every condition. Primary comparisons, 99% intervals: 1.083 [1.050, 1.118], 1.112 [1.070, 1.155] and 1.099 [1.066, 1.134] with 1, 3 and 5 faulty sensors of the known kinds, 1.117 [1.078, 1.158] and
  1.127 [1.081, 1.176] with 3 and 5 of the unseen kinds.
* (b) Without a fault, the new mode's CRPS is 1.064 [1.042, 1.087] times that of the earlier silent mode; the limit was 1.01.
* (c) With three and five faulty sensors it is 7 to 10% less accurate than the earlier mode.

On the development windows the new mode had been 2.5 to 5.6% more accurate than the transformers trained on this situation with three and five faulty sensors. A second computation (`check_operation.py`) gives the same numbers; the result does not depend on a single network (one left out at a time: 1.068 to 1.146 over all conditions).

| UPT, new mode, divided by | no fault | 1 of 11 | 3 of 11 | 5 of 11 | 3 of 11, unseen kinds | 5 of 11, unseen kinds |
|---|---|---|---|---|---|---|
| **transformers trained on this situation, 99% intervals (primary)** | 1.082 [1.049, 1.115] | 1.083 [1.050, 1.118] | 1.112 [1.070, 1.155] | 1.099 [1.066, 1.134] | 1.117 [1.078, 1.158] | 1.127 [1.081, 1.176] |
| transformers trained on this situation | 1.082 [1.057, 1.107] | 1.083 [1.058, 1.109] | 1.112 [1.080, 1.144] | 1.099 [1.074, 1.125] | 1.117 [1.088, 1.147] | 1.127 [1.092, 1.164] |
| transformers of part B, trained on faults in the reports | 1.068 [1.043, 1.094] | 1.068 [1.041, 1.095] | 1.090 [1.060, 1.122] | 1.071 [1.042, 1.100] | 1.100 [1.070, 1.131] | 1.113 [1.077, 1.149] |
| matched transformers with the classical detector | 1.039 [1.016, 1.063] | 1.039 [1.015, 1.064] | 1.057 [1.030, 1.086] | 1.039 [1.013, 1.066] | 1.074 [1.046, 1.103] | 1.084 [1.051, 1.118] |
| matched transformers, take all readings as true | 1.074 [1.049, 1.099] | 1.069 [1.043, 1.095] | 1.091 [1.061, 1.122] | 1.061 [1.034, 1.089] | 1.104 [1.076, 1.134] | 1.111 [1.076, 1.147] |
| UPT, earlier silent mode | 1.064 [1.042, 1.087] | 1.064 [1.041, 1.087] | 1.084 [1.058, 1.112] | 1.068 [1.045, 1.092] | 1.084 [1.057, 1.111] | 1.096 [1.064, 1.128] |
| UPT, told | 1.074 [1.051, 1.098] | 1.076 [1.052, 1.101] | 1.100 [1.069, 1.133] | 1.079 [1.056, 1.103] | 1.079 [1.050, 1.109] | 1.061 [1.026, 1.097] |
| matched transformers, told | 1.074 [1.049, 1.098] | 1.075 [1.050, 1.100] | 1.102 [1.068, 1.138] | 1.085 [1.058, 1.112] | 1.081 [1.051, 1.113] | 1.070 [1.034, 1.108] |
| matched transformers, protected by UPT | 1.002 [0.996, 1.009] | 1.002 [0.996, 1.008] | 1.006 [0.998, 1.013] | 1.004 [0.997, 1.012] | 1.010 [1.004, 1.016] | 1.013 [1.005, 1.021] |
| transformers of part B with the calibration that UPT trusts | 0.964 [0.948, 0.981] | 0.960 [0.940, 0.979] | 0.963 [0.947, 0.979] | 0.939 [0.913, 0.966] | 0.956 [0.937, 0.976] | 0.941 [0.916, 0.966] |
| networks better of 12, against the transformers trained on this situation | 1 | 1 | 1 | 1 | 0 | 1 |
| the same with the networks as units | 1.067 [1.029, 1.106] | 1.069 [1.031, 1.109] | 1.091 [1.043, 1.142] | 1.090 [1.047, 1.134] | 1.101 [1.053, 1.151] | 1.108 [1.057, 1.162] |

| other comparisons | no fault | 1 of 11 | 3 of 11 | 5 of 11 | 3 of 11, unseen kinds | 5 of 11, unseen kinds |
|---|---|---|---|---|---|---|
| UPT, earlier silent mode / transformers trained on this situation | 1.016 [1.009, 1.023] | 1.018 [1.012, 1.024] | 1.025 [1.016, 1.034] | 1.029 [1.020, 1.038] | 1.031 [1.022, 1.040] | 1.029 [1.020, 1.038] |
| transformers trained on this situation / those of part B | 0.987 [0.982, 0.993] | 0.986 [0.980, 0.991] | 0.981 [0.976, 0.986] | 0.974 [0.966, 0.981] | 0.985 [0.979, 0.990] | 0.987 [0.981, 0.992] |
| transformers of part B with the calibration that UPT trusts / without | 1.108 [1.077, 1.140] | 1.113 [1.076, 1.151] | 1.132 [1.094, 1.172] | 1.140 [1.096, 1.186] | 1.151 [1.109, 1.194] | 1.183 [1.131, 1.237] |
| matched transformers protected by UPT / not protected | 1.071 [1.048, 1.095] | 1.067 [1.042, 1.092] | 1.085 [1.057, 1.113] | 1.056 [1.031, 1.081] | 1.094 [1.067, 1.121] | 1.097 [1.066, 1.129] |

| in percent | 1 of 11 | 3 of 11 | 5 of 11 | 3 of 11, unseen kinds | 5 of 11, unseen kinds |
|---|---|---|---|---|---|
| false calibration readings not used / true ones not used | 42 / 10.7 | 43 / 11.2 | 42 / 11.7 | 39 / 10.4 | 34 / 10.7 |
| false reports recognized / false alarms, new mode | 42 / 11.0 | 44 / 11.6 | 43 / 12.3 | 39 / 10.7 | 35 / 11.1 |
| the same, earlier silent mode | 6 / 0.5 | 5 / 0.5 | 5 / 0.6 | 1 / 0.5 | 1 / 0.6 |

Coverage of the central 90% intervals in percent (no fault, 1, 3, 5 of 11, 3 and 5 of the unseen kinds): new mode 92/93/93/93/93/93; earlier silent mode 92/92/93/93/92/92; UPT, told 92/93/93/93/93/94; transformers trained on this situation 92/92/92/92/92/92; transformers of part B 91/91/92/92/91/91; matched transformers, take all readings as true 91/92/92/92/92/92.

*The earlier silent mode*, which takes the readings of the calibration rows as true, in the same situation:

| UPT, earlier silent mode, divided by | no fault | 1 of 11 | 3 of 11 | 5 of 11 | 3 of 11, unseen kinds | 5 of 11, unseen kinds |
|---|---|---|---|---|---|---|
| transformers trained on this situation | 1.016 [1.009, 1.023] | 1.018 [1.012, 1.024] | 1.025 [1.016, 1.034] | 1.029 [1.020, 1.038] | 1.031 [1.022, 1.040] | 1.029 [1.020, 1.038] |
| transformers of part B, trained on faults in the reports | 1.003 [0.994, 1.012] | 1.004 [0.995, 1.013] | 1.005 [0.996, 1.015] | 1.002 [0.992, 1.012] | 1.015 [1.006, 1.025] | 1.015 [1.007, 1.023] |
| matched transformers, take all readings as true | 1.009 [1.002, 1.015] | 1.005 [0.998, 1.012] | 1.006 [0.998, 1.014] | 0.993 [0.984, 1.002] | 1.019 [1.011, 1.027] | 1.014 [1.004, 1.023] |
| matched transformers with the classical detector | 0.976 [0.967, 0.986] | 0.977 [0.967, 0.987] | 0.975 [0.965, 0.985] | 0.973 [0.963, 0.983] | 0.991 [0.984, 0.999] | 0.989 [0.981, 0.997] |
| UPT, told | 1.009 [1.005, 1.014] | 1.011 [1.005, 1.018] | 1.015 [1.006, 1.024] | 1.010 [0.996, 1.024] | 0.996 [0.986, 1.006] | 0.968 [0.953, 0.984] |

It is thus about as accurate as the transformers of part B and 2 to 3% less accurate than the transformers trained on this situation.

*Knowing the false readings would not help here.* Divided by the CRPS of the transformers trained on this situation, UPT that is told every false reading, also those in the calibration rows, has 1.007, 1.010 and 1.019 (1, 3 and 5 faulty sensors of the known kinds) and 1.035 and 1.063 (3 and 5 of the
unseen kinds); matched transformers that are told have 1.008, 1.008, 1.014, 1.033 and 1.053; matched transformers that take all readings as true have 1.013, 1.019, 1.036, 1.012 and 1.015 (quotients of the rows above). With calibration rows between the reports, a part of the calibration shows how a sensor behaves after
its fault began, and whoever leaves out all false readings gives this away. A mode that leaves out false readings, however well it finds them, therefore cannot be expected to beat the transformers trained on this situation, and no second attempt of this kind is planned for it.

*Why the new mode failed.* It did not use 10 to 12% of the true calibration readings (0.6 to 1.8% on the development windows), and as many of the true readings in the reports. The shares differ between the networks: rivers 18, 19 and 16% (ca_flow, gb_level, de_level), wind in Great Britain 12, humidity 11, waves 10, the other six 1 to 7%.
The cause is a mistake in the development. The forward pass starts from the first eight calibration rows. The stored development windows (`dev_third_panels`) carry no times, and their calibration rows are in random order; the faults were put in and the rows were judged as if this order were the order of time. Eight rows in random order cover the range
of the whole window. In the test the rows really are in the order of time, as planned. The standard deviation of a sensor's first eight readings is there .23, .27 and .46 times that of all 48 (medians on ca_flow, gb_level and de_level); on the development windows it is .90 to .94 times. True readings that come later then look false, are not used, and the later passes do not recover from this. This was checked after the scoring
on 21 of the scored windows without a fault (ca_flow, gb_level, de_level, gb_wind, at_humid, us_tide; no answer was scored again): the forward pass did not use 22.6% of the true readings, and 15.2% were still not used at the end. The same judge, started from all readings, leaves out 0.03%.

The laboratory (item 8) and the development windows of item 9 have their real order of time. The program of item 9 begins with the same forward pass, however; whether its plan has to be changed is decided on development windows before any of its scores exists.

### Second change of the plan of item 9, 26 December 2026, 22:49 (IST), before any of its scores existed

The outcome of item 6 shows that the forward pass of `stream.py`, which knows only the first eight calibration rows at first, can call many true readings false when the rows are in the order of time, and that the
later passes do not always correct this. The judging of the calibration rows in `groups.py` began with the same forward pass. It now begins twice, with the readings that the forward pass trusts and with all readings. As before, the set of trusted readings that gives the calibration the largest probability is taken, now among the
sets on both ways. Constants, networks, windows, comparisons and hypotheses stay as they are. UPT with the silent mode of item 6, a secondary comparison, stays as it was, too.
The change was tried on development windows only, with the stand-ins and averaged weights. On the 72 windows of the four networks on which the final design had been scored, the CRPS with two beginnings is .980 [.965, .995] times that with one (geometric mean over the windows; 13 better, 5 worse, 54 unchanged, from .71 to 1.03),
and 0.6% instead of 1.8% of the true calibration readings are not used. On 63 healthy windows of the laboratory (temperature) it is 1.001 [.996, 1.007] (5 better, 5 worse, 53 unchanged). On 24 of the scored windows of item 6 (without a fault, six networks), of which only the calibration rows were looked at again,
the judge did not use 4.6% of the true readings with one beginning (up to 28% on gb_wind) and 0.4% with two.
One idea was tried and dropped: a sensor that fails during the calibration could be calibrated again with its rows after the failure. Even when every failure is known, this does not make UPT more accurate (1.00 to 1.04 on 96 development windows, depending on the condition and on the number of rows that are asked for).

### Comparisons B of the second test: UPT against TabPFN-3.5, 27 December 2026, 00:04 (IST)

The plan of the second test (above) contains three primary comparisons of UPT_all with TabPFN-3.5, which could not be computed because the licence key was rejected. The owner of the key renewed it on 26 December 2026. TabPFN-3.5 was then
scored once, from 23:52 to 00:02, on the windows of the plan (every third target, 1,773 windows). Its settings are those of the first test. On twelve development windows its answers were equal to the stored ones of the first test
(largest difference of the log density and of the mean: 0.0000). `tabpfn_second.py` had got options for its own answers only and for the work in parts (commit f076d12, before the run); the score of a window does not depend on them. The scores of UPT are the ones of 25 December 2026.
Three windows with a constant target in the calibration are left out, as planned.

CRPS ratios with 99.55% intervals (eleven comparisons, as planned) and the P values of the two-sided paired t test over the 112 groups; 1,770 windows:

| lost sensors | B: UPT_all / TabPFN-3.5 | groups with the lower error | networks as units (7): ratio, 95% interval, better |
|---|---|---|---|
| 0 | 0.941 [0.922, 0.960], P = 4.5e-14 | 93 of 112 | 0.925 [0.863, 0.992], 7 of 7 |
| 3 | 0.934 [0.912, 0.956], P = 1.7e-13 | 97 of 112 | 0.919 [0.844, 1.001], 7 of 7 |
| 6 | 0.906 [0.879, 0.935], P = 2.3e-15 | 107 of 112 | 0.893 [0.793, 1.006], 7 of 7 |
| 9 (secondary, 95% interval) | 0.857 [0.831, 0.883] | 112 of 112 | 0.848 [0.718, 1.002], 7 of 7 |

By the rule of the plan, UPT is more accurate than TabPFN-3.5 with 0, 3 and 6 lost sensors. What belongs to this outcome:

* Part of the lead comes from the training data and not from the design. The three matched transformers together, trained on the same data as UPT, have 0.941, 0.938, 0.915 and 0.895 times the error of TabPFN-3.5. With all sensors they are as good as UPT_all;
  only with six and nine lost sensors is UPT_all ahead of them. TabPFN-3.5 was trained on artificial tables, while the networks of UPT were trained on earlier data of these seven sensor networks.
* One UPT (mean of the scores of the three seeds) has 0.946, 0.939, 0.911 and 0.860 times the error of TabPFN-3.5.
* The lead is largest for air pressure (0.787, 0.750, 0.670, 0.571) and smallest for river flow with all sensors (0.984). Without one network at a time the ratios stay between 0.929 and 0.957, 0.923 and 0.954, 0.897 and 0.933, 0.846 and 0.891.
* Squared error: 0.912, 0.904, 0.869 and 0.835. Coverage of the central 90% interval: UPT 93.3, 93.6, 94.0 and 94.3%, TabPFN-3.5 89.3, 91.5, 93.2 and 94.2%.
* Check: the ratios, intervals and P values were computed a second time without the functions of `analyze_second.py`, with equal results. All 3,617 values of the analysis of 25 December are unchanged.

TabPFN-3.5 as the reader of UPT_all, a planned secondary analysis, is still missing. TabICLv2 had been added to the second test because TabPFN-3.5 could not be run; its results stay as they are.

### Outcome of item 9 (conditions of operation: calibration first, changing conditions, failures at any time), 27 December 2026, 00:27 (IST)

346 windows of the twelve networks in 60 groups and 784 windows of the laboratory were scored once, after the plan had been published at 20:59 and changed at 21:20 and 22:49, before any score existed. The laboratory was finished at 00:11, the networks at 00:20.
**One of the five hypotheses is met.** UPT is not more accurate than the opponent on the twelve networks.

| primary comparison: UPT / the two transformers trained for exactly this situation | ratio, 99% interval | rule | |
|---|---|---|---|
| P1: twelve networks, no failure | 1.014 [0.982, 1.047] | upper end at most 1.02 | **not met** |
| P2: twelve networks, three failures of known kinds | 1.006 [0.977, 1.035] | interval below one | **not met** |
| P3: twelve networks, five failures of unknown kinds | 1.028 [0.986, 1.071] | interval below one | **not met** |
| P4: laboratory (humidity), healthy days | 0.992 [0.967, 1.016] | upper end at most 1.02 | met |
| P5: laboratory (humidity), false calibration readings | 0.940 [0.883, 1.001] | interval below one | **not met**, by 0.001 |

As announced in the plan: P1 fails, so the weakness that item 8 had shown is repaired in the laboratory only and not on the twelve networks. All intervals contain one, so a difference between UPT and the opponent has not been shown in either direction; the
limit of 1.02 for the words "as good as" is not met on the networks.

What else can be said:

* *The repair helps, but it is not enough.* On the networks the new mode has 0.800, 0.797 and 0.853 times the error of the silent mode of item 6, whose defect is described in the outcome of item 6. It is 5, 7 and 4% more accurate than the transformers of item 6, which were trained on failures at any
  time but with calibration rows and reports mixed in time, and 8, 8 and 3% more accurate than those of part B. The opponent is really the stronger one: 0.934, 0.928 and 0.936 times the error of the transformers of item 6.
* *Even a perfect judge would gain little.* UPT that is told every false reading has 0.996, 0.968 and 0.933 times the error of the opponent (quotients of the rows below). With the calibration first, most of the error comes from the changed conditions, which all systems share, and not from the failures: UPT's reader alone, which takes
  all readings as true, has 1.001, 1.037 and 1.039 times the error of the opponent.
* *The judge is careful now.* It calls 6% of the true reports false (item 6: 32 to 34%), and it recognizes few false ones: 29% with three failures of the known kinds and 15% with five of the unknown kinds. In the laboratory it recognizes 74% of the false reports and calls 0.9% of the true ones false.
* *Laboratory, secondary.* From 12 March on, the ratio is 0.972 [0.952, 0.992] over all reports and 0.915 [0.873, 0.959] over the reports with a false reading (95% intervals).
* *Not a matter of a single network.* With one network left out at a time, the ratios stay between 1.005 and 1.019, 0.998 and 1.012, and 1.019 and 1.042. If every window has the same weight, they are 1.013, 0.964 and 1.002. Permutation tests over the groups give P = .25, .58 and .09, over the networks .16, .79 and .11.
* *Checks.* `check_operation.py` computes the primary comparisons a second time from the single scores and gives the same numbers. (Its pattern for file names was widened for this, because the networks had been scored in more than ten parts.)
  Most windows were scored on processors of Modal with the same programs, versions and random numbers (`modal_map.py`). Four windows were scored on both machines: the trusted readings are equal, and the mean CRPS of a window differs by at most 0.1% (another processor rounds differently).

(A) Twelve networks, 346 windows in 60 groups, CRPS ratios with 95% intervals unless stated otherwise.

| UPT, new mode, divided by | no failure | three known failures | five unknown failures |
|---|---|---|---|
| **the opponent, 99% intervals (primary)** | 1.014 [0.982, 1.047] | 1.006 [0.977, 1.035] | 1.028 [0.986, 1.071] |
| the same, networks as units, 95% intervals, networks better of 12 | 1.014 [0.994, 1.035], 7 | 1.003 [0.979, 1.027], 7 | 1.033 [0.991, 1.077], 3 |
| the opponent without averaged weights | 1.015 [0.989, 1.042] | 1.012 [0.989, 1.035] | 1.030 [0.998, 1.063] |
| transformers of item 6 | 0.947 [0.916, 0.979] | 0.934 [0.908, 0.960] | 0.962 [0.924, 1.000] |
| transformers of part B, trained on faults in the reports | 0.917 [0.883, 0.953] | 0.920 [0.890, 0.952] | 0.966 [0.928, 1.005] |
| matched transformers, take all readings as true | 0.948 [0.912, 0.984] | 0.918 [0.888, 0.948] | 0.916 [0.875, 0.958] |
| matched transformers with the classical detector | 0.862 [0.824, 0.901] | 0.859 [0.826, 0.893] | 0.925 [0.888, 0.964] |
| UPT's reader alone, takes all readings as true | 1.013 [0.987, 1.039] | 0.970 [0.945, 0.996] | 0.989 [0.953, 1.026] |
| UPT, told | 1.018 [0.997, 1.039] | 1.040 [1.009, 1.071] | 1.101 [1.057, 1.148] |
| UPT with the silent mode of item 6 | 0.800 [0.750, 0.854] | 0.797 [0.746, 0.851] | 0.853 [0.806, 0.903] |
| *opponent / transformers of item 6* | 0.934 [0.911, 0.958] | 0.928 [0.907, 0.950] | 0.936 [0.915, 0.957] |
| *opponent with / without averaged weights* | 1.001 [0.991, 1.012] | 1.006 [0.996, 1.017] | 1.002 [0.993, 1.012] |
| *UPT with the silent mode of item 6 / transformers of item 6* | 1.183 [1.122, 1.247] | 1.172 [1.112, 1.234] | 1.127 [1.075, 1.183] |

| in percent | no failure | three known failures | five unknown failures |
|---|---|---|---|
| new mode: false calibration readings not used / true ones not used | - / 0.4 | 8.0 / 0.4 | 1.6 / 0.3 |
| new mode: false reports recognized / true ones called false | - / 5.7 | 28.7 / 6.0 | 14.9 / 5.8 |
| mode of item 6: false calibration readings not used / true ones not used | - / 14.4 | 41.9 / 15.0 | 37.3 / 14.7 |
| mode of item 6: false reports recognized / true ones called false | - / 31.5 | 64.9 / 34.2 | 60.6 / 33.5 |
| new mode: reports in which changed conditions are more probable | 6.4 | 5.8 | 12.4 |

Coverage of the central 90% intervals in percent (no failure, three known, five unknown failures): UPT 87/87/87; UPT, told 89/89/90; opponent 89/89/89; UPT with the silent mode of item 6 70/68/67; transformers of item 6 81/81/81; matched transformers that take all readings as true 81/81/81.

(B) Laboratory, relative humidity, 784 windows, CRPS ratios with 95% intervals unless stated otherwise.

| UPT, new mode, divided by | healthy days | healthy days, days as units | healthy days, 8 and 9 March | from 12 March | false calibration readings | no false calibration reading | from 12 March, reports with a false reading | from 12 March, reports without a false reading |
|---|---|---|---|---|---|---|---|---|
| units, windows, reports | 50, 400, 18868 | 8, 400, 18868 | 50, 100, 4706 | 46, 384, 14772 | 31, 102, 3470 | 46, 282, 11302 | 38, 384, 1496 | 46, 384, 13276 |
| **the opponent, 99% intervals (primary: healthy days; false calibration readings)** | 0.992 [0.967, 1.016] | 0.988 [0.951, 1.027] | 0.984 [0.937, 1.032] | 0.972 [0.945, 0.999] | 0.940 [0.883, 1.001] | 0.982 [0.955, 1.010] | 0.915 [0.859, 0.974] | 0.983 [0.959, 1.008] |
| the opponent without averaged weights | 0.975 [0.956, 0.995] | 0.969 [0.943, 0.996] | 0.974 [0.935, 1.016] | 0.963 [0.943, 0.983] | 0.927 [0.883, 0.973] | 0.973 [0.952, 0.994] | 0.905 [0.861, 0.951] | 0.974 [0.955, 0.993] |
| transformers of item 6 | 0.986 [0.966, 1.006] | 0.987 [0.950, 1.026] | 0.985 [0.954, 1.017] | 0.953 [0.921, 0.985] | 0.930 [0.867, 0.997] | 0.964 [0.935, 0.995] | 0.855 [0.785, 0.932] | 0.977 [0.954, 1.001] |
| transformers of part B, trained on faults in the reports | 0.915 [0.887, 0.944] | 0.913 [0.878, 0.951] | 0.903 [0.853, 0.955] | 0.895 [0.868, 0.923] | 0.896 [0.852, 0.941] | 0.898 [0.867, 0.931] | 0.917 [0.865, 0.971] | 0.895 [0.867, 0.925] |
| matched transformers, take all readings as true | 0.982 [0.962, 1.002] | 0.983 [0.946, 1.021] | 0.992 [0.960, 1.026] | 0.925 [0.884, 0.969] | 0.902 [0.818, 0.993] | 0.933 [0.896, 0.970] | 0.750 [0.664, 0.847] | 0.971 [0.947, 0.997] |
| matched transformers with the classical detector | 0.811 [0.781, 0.843] | 0.815 [0.760, 0.874] | 0.769 [0.716, 0.826] | 0.837 [0.806, 0.870] | 0.862 [0.815, 0.911] | 0.838 [0.802, 0.875] | 0.830 [0.776, 0.889] | 0.843 [0.811, 0.876] |
| UPT's reader alone, takes all readings as true | 0.984 [0.971, 0.998] | 0.985 [0.962, 1.009] | 0.995 [0.969, 1.022] | 0.942 [0.907, 0.979] | 0.907 [0.833, 0.986] | 0.951 [0.919, 0.983] | 0.771 [0.700, 0.848] | 0.987 [0.968, 1.006] |
| UPT, told | 1.012 [0.994, 1.029] | 1.015 [0.994, 1.037] | 1.017 [0.986, 1.050] | 0.941 [0.906, 0.977] | 0.902 [0.804, 1.012] | 0.949 [0.913, 0.985] | 0.838 [0.758, 0.925] | 0.959 [0.930, 0.989] |
| UPT with the silent mode of item 6 | 0.920 [0.883, 0.960] | 0.903 [0.844, 0.966] | 0.893 [0.825, 0.968] | 0.913 [0.882, 0.944] | 0.932 [0.892, 0.975] | 0.909 [0.872, 0.948] | 0.888 [0.824, 0.956] | 0.921 [0.889, 0.954] |
| *opponent / transformers of item 6* | 0.994 [0.980, 1.008] | 0.999 [0.969, 1.030] | 1.001 [0.974, 1.029] | 0.980 [0.961, 1.000] | 0.989 [0.943, 1.037] | 0.982 [0.963, 1.001] | 0.935 [0.875, 0.998] | 0.994 [0.980, 1.009] |
| *opponent with / without averaged weights* | 0.983 [0.978, 0.989] | 0.981 [0.969, 0.992] | 0.991 [0.979, 1.002] | 0.990 [0.984, 0.997] | 0.986 [0.971, 1.001] | 0.991 [0.983, 0.998] | 0.989 [0.969, 1.009] | 0.991 [0.985, 0.997] |
| *UPT with the silent mode of item 6 / transformers of item 6* | 1.071 [1.032, 1.112] | 1.093 [1.017, 1.175] | 1.102 [1.029, 1.181] | 1.044 [1.002, 1.087] | 0.997 [0.934, 1.064] | 1.061 [1.012, 1.111] | 0.964 [0.864, 1.074] | 1.062 [1.026, 1.098] |
| CRPS in percentage points: UPT, new mode / opponent | 0.448 / 0.453 | 0.447 / 0.452 | 0.582 / 0.585 | 0.512 / 0.527 | 0.513 / 0.550 | 0.509 / 0.515 | 0.498 / 0.550 | 0.515 / 0.521 |

Recognized false readings and true ones called false in percent: healthy days, calibration - / 0.4 and reports - / 0.9 (mode of item 6: 1.7 and 3.9); from 12 March, calibration 19 / 0.2 and reports 74 / 0.9 (mode of item 6: 47 / 2.8 and 86 / 4.5). Coverage of the central 90% intervals: healthy days UPT 92, opponent 92,
transformers of item 6 88; from 12 March 93, 93 and 88.

### Outcome of item 7 (certified intervals although a sensor fails during the calibration), 27 December 2026, 00:28 (IST)

`certify_failing.py` ran once, on 299 windows in 60 groups with 47.2 complete calibration rows on average and six reports each. **The hypothesis is met:** the union of the eleven intervals covers at least as many targets as guaranteed in all three conditions, and no 95% interval lies below the guarantee. With an impostor in the calibration, a sensor that
repeats the target there and is wrong in the reports, the ordinary interval covers 30% of the targets instead of 90%, the union 97%. The certificate of part D, which has no guarantee here, covers as many targets, but its intervals are longer then (1.82 against 1.26 times the ordinary length without a fault).

| alpha = 0.05, guarantee 90% | no fault | one sensor fails | impostor |
|---|---|---|---|
| **union of the eleven intervals, densities from the columns of each set** | 98.4 [97.6, 99.1] | 98.7 [98.0, 99.4] | 97.2 [96.2, 98.3] |
| certificate of part D (densities from all columns) | 98.4 [97.7, 99.2] | 98.6 [97.9, 99.4] | 97.9 [97.0, 98.7] |
| ordinary interval | 95.8 [94.7, 96.9] | 95.9 [94.8, 96.9] | 30.1 [24.8, 35.4] |
| length of the union / ordinary interval without a fault | 1.383 [1.309, 1.461] | 1.367 [1.317, 1.419] | 1.259 [1.176, 1.349] |
| the same for the certificate of part D | 1.419 [1.337, 1.506] | 1.389 [1.334, 1.447] | 1.818 [1.676, 1.972] |

| alpha = 0.1, guarantee 80% | no fault | one sensor fails | impostor |
|---|---|---|---|
| **union of the eleven intervals, densities from the columns of each set** | 96.3 [95.2, 97.4] | 96.8 [95.8, 97.8] | 92.9 [91.5, 94.4] |
| certificate of part D (densities from all columns) | 96.9 [96.0, 97.9] | 97.3 [96.4, 98.1] | 95.5 [94.0, 97.0] |
| ordinary interval | 91.2 [89.7, 92.6] | 92.0 [90.6, 93.4] | 24.4 [20.0, 28.9] |
| length of the union / ordinary interval without a fault | 1.335 [1.300, 1.371] | 1.349 [1.313, 1.387] | 1.189 [1.155, 1.223] |
| the same for the certificate of part D | 1.405 [1.359, 1.452] | 1.425 [1.376, 1.475] | 1.717 [1.601, 1.841] |

| central 90% intervals | no fault | one sensor fails | impostor |
|---|---|---|---|
| UPT, silent mode of item 6 | 91.5 [89.6, 93.3] | 91.5 [89.5, 93.4] | 58.0 [53.3, 62.6] |
| UPT, silent mode of the third test | 90.4 [88.3, 92.5] | 91.1 [89.3, 92.9] | 70.2 [66.5, 73.9] |
| matched transformers, take all readings as true | 90.6 [88.8, 92.5] | 90.8 [88.9, 92.7] | 16.5 [13.1, 19.9] |
| transformers of part B | 91.0 [88.7, 93.2] | 90.8 [88.5, 93.1] | 39.0 [34.4, 43.6] |
| transformers of item 6 | 90.8 [88.6, 93.1] | 91.4 [89.5, 93.4] | 18.4 [14.7, 22.2] |
| UPT, told | 91.2 [89.3, 93.1] | 91.0 [89.0, 93.0] | 92.5 [90.9, 94.1] |

### Outcome of item 1 (the calibration first), 27 December 2026, 00:28 (IST)

351 windows in 60 groups; the silent mode is the one of the third test (`silent.py`), not the later one of item 9. **When conditions change after the calibration, UPT has no lead.** With announced failures no difference to the matched transformers is seen. With silent failures its error is 3 to 5% higher than that of the transformers trained on faults
(95% intervals contain one with 1, 2 and 3 faulty sensors, but not without a fault: 1.055 [1.008, 1.104]) and 9 to 10% higher than that of transformers that are told. The reason was found in items 6 and 8 and is treated in item 9: true readings under new conditions are called false (17% here, the classical detector 22%).

| comparison | lost or faulty | ratio | P | groups better | networks as units |
|---|---|---|---|---|---|
| A: UPT / matched, announced | 0 | 1.000 [0.973, 1.027] | 0.99 | 29 of 60 | 0.995 [0.957, 1.034], 5 |
| A: UPT / matched, announced | 3 | 1.004 [0.980, 1.028] | 0.76 | 28 of 60 | 0.997 [0.961, 1.034], 5 |
| A: UPT / matched, announced | 6 | 0.993 [0.972, 1.015] | 0.54 | 32 of 60 | 0.985 [0.953, 1.018], 7 |
| A: UPT / matched, announced | 9 | 0.992 [0.977, 1.008] | 0.35 | 38 of 60 | 0.988 [0.971, 1.004], 7 |
| B: UPT, not told / trained on faults | 1 | 1.047 [0.997, 1.100] | 0.063 | 19 of 60 | 1.033 [0.958, 1.115], 3 |
| B: UPT, not told / trained on faults | 2 | 1.043 [0.996, 1.091] | 0.073 | 20 of 60 | 1.032 [0.967, 1.100], 2 |
| B: UPT, not told / trained on faults | 3 | 1.033 [0.989, 1.078] | 0.14 | 26 of 60 | 1.023 [0.956, 1.095], 4 |
| C: UPT, not told / matched, told | 0 | 1.099 [1.048, 1.153] | 0.0002 | 12 of 60 | 1.085 [1.015, 1.160], 2 |
| C: UPT, not told / matched, told | 1 | 1.097 [1.049, 1.149] | 0.00013 | 10 of 60 | 1.085 [1.016, 1.158], 2 |
| C: UPT, not told / matched, told | 2 | 1.086 [1.042, 1.132] | 0.00017 | 12 of 60 | 1.078 [1.020, 1.140], 2 |
| C: UPT, not told / matched, told | 3 | 1.094 [1.045, 1.146] | 0.00025 | 14 of 60 | 1.081 [1.021, 1.144], 1 |

The errors of all systems are two to three times those with calibration rows and reports mixed in time, on the same windows (1.8 to 3.4 times), and their nominal 90% intervals cover 68 to 81% of the targets.

*Certified intervals.* They have no guarantee here, because calibration rows and reports are not exchangeable, and they do not reach it: with announced failures the target is covered under all 2,048 sets at once in 64% of the reports instead of 90% (ordinary intervals: 19%).

| | a = 0.05, guarantee 90% | a = 0.1, guarantee 80% |
|---|---|---|
| **Theorem 6 (a):** target covered under all 2,048 sets of lost sensors at once | 63.7 [57.3, 70.0] | 52.2 [45.7, 58.7] |
| the same for ordinary intervals (one threshold per set) | 18.6 [13.0, 24.2] | 9.6 [5.5, 13.6] |
| average set: certified | 94.1 [92.1, 96.0] | 92.0 [89.7, 94.2] |
| average set: ordinary | 82.4 [79.3, 85.5] | 75.0 [71.5, 78.4] |
| length certified / ordinary, 0 lost sensors | 1.54 [1.49, 1.60] | 1.65 [1.59, 1.72] |
| length certified / ordinary, 3 lost sensors | 1.57 [1.52, 1.62] | 1.71 [1.65, 1.76] |
| length certified / ordinary, 6 lost sensors | 1.69 [1.64, 1.76] | 1.86 [1.79, 1.93] |
| length certified / ordinary, 9 lost sensors | 1.78 [1.70, 1.87] | 1.94 [1.86, 2.03] |
| **Theorem 6 (b):** target covered whatever one silent sensor reports | 54.9 [46.6, 63.1] | 45.7 [38.0, 53.4] |
| target covered whatever two silent sensors report | 53.2 [45.3, 61.0] | 44.8 [37.4, 52.1] |
| length for one silent sensor / ordinary interval of all sensors, no fault | 0.52 [0.37, 0.72] | 0.42 [0.29, 0.62] |
| length for two silent sensors / ordinary interval, no fault | 0.76 [0.56, 1.02] | 0.65 [0.46, 0.91] |
| one artificial fault, interval for one silent sensor: covered | 66.2 [57.9, 74.5] | 59.0 [50.6, 67.3] |
| ordinary interval of all sensors under the most harmful single false reading | 41.5 [34.1, 48.8] | 28.3 [22.1, 34.5] |

Nominal 90% intervals without a certificate, without a fault and under the most harmful single false reading: UPT's density 75.4 [71.9, 78.9] and 24.6 [19.3, 30.0]; matched transformers 80.2 [77.3, 83.0] and 35.6 [30.1, 41.1]; transformers trained on faults 75.0 [71.3, 78.8] and 36.4 [31.1, 41.7].

*Seen only after these results:* with silent failures the certificate often gives no interval at all, because no set of sensors is consistent with the calibration. If the calibration is representative and at most k readings are false, this happens with probability 2a at most (Theorem 6). It happened in 0.1% of the reports without a fault in part D
(k = 1, a = .05) and in 29% here, most often for the rivers (83, 62 and 44% of the reports of ca_flow, gb_level and de_level). Where an interval was given, it covered 93% of the targets (mean of the groups 90.6% [86.8, 94.5]); with k = 2: 23% without an interval, 93% covered. The certificate for silent failures therefore mostly says that it cannot answer when its condition is violated, while
ordinary intervals are given for every report and cover 82%. This is an observation, not a planned result.

### Outcome of item 2 (the chosen numbers of the silent mode), 27 December 2026, 00:28 (IST)

96 development windows. If one of the numbers (chance of a failure before the first report, of a failure and of a recovery per report, width of the density of false readings) is halved or doubled, or if 4, 8 or 32 instead of 16 sets are answered, the CRPS with 0, 1 and 3 faulty sensors changes by at most 0.3%.

### Outcome of item 4 (certified diagnosis), 27 December 2026, 00:28 (IST)

`diagnose.py` ran once on every second window with enough complete rows. **The theorem is not contradicted:** 0.7 to 1.8% of the reports contain an error (a sensor named wrongly or a wrong number) for a = .05, where at most 10% are guaranteed, and 1.9 to 4.3% for a = .1 (at most 20%). The rule is thus careful. Its price: about half of the false readings are named with one faulty sensor and
about a third with three (K = 2); of the largest ones, more than five standard deviations off, up to 96%.

| a | K | faulty sensors | reports with an error (guarantee at most 200a) | alarms | false readings named | by size <1 / 1-2 / 2-3 / 3-5 / >5 SD |
|---|---|---|---|---|---|---|
| 0.05 | 1 | 0 | 1.8 [1.6, 2.1] | 0.1 | - | - |
| 0.05 | 1 | 1 | 1.5 [1.2, 1.7] | 0.3 | 47.9 | 20 / 48 / 66 / 74 / 91 |
| 0.05 | 1 | 2 | 1.4 [1.1, 1.7] (*) | 7.3 | 32.5 | 11 / 27 / 37 / 45 / 58 |
| 0.05 | 1 | 3 | 1.4 [1.1, 1.7] (*) | 14.1 | 21.4 | 6 / 19 / 27 / 30 / 45 |
| 0.05 | 2 | 0 | 1.2 [1.0, 1.4] | 0.0 | - | - |
| 0.05 | 2 | 1 | 0.9 [0.7, 1.1] | 0.0 | 40.2 | 14 / 39 / 56 / 62 / 87 |
| 0.05 | 2 | 2 | 0.8 [0.6, 1.0] | 0.0 | 38.3 | 13 / 35 / 47 / 59 / 82 |
| 0.05 | 2 | 3 | 0.7 [0.5, 1.0] (*) | 2.3 | 29.5 | 8 / 27 / 40 / 45 / 71 |
| 0.1 | 1 | 0 | 4.3 [3.8, 4.8] | 0.2 | - | - |
| 0.1 | 1 | 1 | 3.6 [3.2, 4.1] | 1.1 | 56.4 | 26 / 59 / 76 / 86 / 96 |
| 0.1 | 1 | 2 | 3.6 [3.1, 4.2] (*) | 10.9 | 36.9 | 14 / 34 / 44 / 48 / 59 |
| 0.1 | 1 | 3 | 3.4 [2.8, 3.9] (*) | 20.5 | 23.5 | 8 / 21 / 29 / 33 / 40 |
| 0.1 | 2 | 0 | 3.0 [2.6, 3.4] | 0.0 | - | - |
| 0.1 | 2 | 1 | 2.3 [2.0, 2.7] | 0.0 | 51.4 | 21 / 51 / 72 / 83 / 96 |
| 0.1 | 2 | 2 | 2.1 [1.8, 2.4] | 0.1 | 49.8 | 19 / 49 / 67 / 76 / 94 |
| 0.1 | 2 | 3 | 1.9 [1.6, 2.3] (*) | 3.9 | 38.7 | 13 / 37 / 52 / 60 / 79 |

(*) more faulty sensors than K; the reports may contain more than K false readings, for which only the alarm is guaranteed.

*Laboratory* (nothing is guaranteed there, because the reports come after the calibration; 950 complete reports, `results/lab_diagnosis.json`). With a = .05 and K = 2, 98, 89 and 13% of the false readings are named in reports with one, two and three of them; in 81% of the reports with three an alarm is given instead. 0.01% of the true readings are named as false.

### Outcome of item 5 with the calibration first, 27 December 2026, 00:28 (IST)

351 windows in 60 groups. With nine lost sensors the memory lowers the error of both by 11%. (The prediction of at least a fifth was made for calibration rows between the reports, and it was met there; with the calibration first, the development windows had shown 9 to 10%.) As expected, there is no difference
between UPT and the matched transformers.

| ratio | 0 lost | 3 lost | 6 lost | 9 lost | networks as units, 9 lost |
|---|---|---|---|---|---|
| UPT / matched | 1.000 [0.973, 1.027] | 1.004 [0.980, 1.028] | 0.994 [0.972, 1.015] | 0.993 [0.977, 1.009] | 0.988 [0.971, 1.005], 7 |
| UPT with memory / matched | 0.975 [0.946, 1.004] | 0.961 [0.934, 0.988] | 0.929 [0.903, 0.955] | 0.885 [0.862, 0.909] | 0.885 [0.851, 0.920], 12 |
| matched with memory / matched | 0.973 [0.964, 0.983] | 0.959 [0.949, 0.970] | 0.936 [0.922, 0.949] | 0.893 [0.876, 0.909] | 0.896 [0.873, 0.919], 12 |
| UPT, memory columns always used / matched | 0.990 [0.957, 1.025] | 0.971 [0.937, 1.005] | 0.937 [0.901, 0.974] | 0.885 [0.852, 0.920] | 0.887 [0.837, 0.940], 11 |
| matched, memory columns always used / matched | 0.978 [0.960, 0.998] | 0.961 [0.940, 0.982] | 0.931 [0.906, 0.957] | 0.883 [0.856, 0.911] | 0.887 [0.852, 0.924], 11 |
| target interpolated in time, no sensor / matched | 1.902 [1.642, 2.203] | 1.810 [1.579, 2.075] | 1.672 [1.476, 1.894] | 1.420 [1.287, 1.567] | 1.426 [1.136, 1.788], 0 |
| UPT with memory / matched with memory | 1.001 [0.977, 1.026] | 1.001 [0.978, 1.025] | 0.993 [0.972, 1.014] | 0.992 [0.973, 1.011] | 0.988 [0.968, 1.009], 8 |
| UPT with memory / UPT | 0.975 [0.961, 0.989] | 0.957 [0.942, 0.973] | 0.934 [0.918, 0.952] | 0.891 [0.873, 0.910] | 0.896 [0.864, 0.929], 12 |
| UPT, memory columns always used / matched, memory columns always used | 1.012 [0.988, 1.037] | 1.010 [0.986, 1.035] | 1.006 [0.983, 1.030] | 1.002 [0.977, 1.029] | 0.999 [0.975, 1.025], 7 |
| UPT with memory / target interpolated in time, no sensor | 0.512 [0.441, 0.596] | 0.531 [0.460, 0.612] | 0.555 [0.488, 0.633] | 0.623 [0.562, 0.692] | 0.621 [0.483, 0.799], 12 |
| matched / target interpolated in time, no sensor | 0.526 [0.454, 0.609] | 0.552 [0.482, 0.633] | 0.598 [0.528, 0.678] | 0.704 [0.638, 0.777] | 0.701 [0.559, 0.880], 12 |
| matched with memory / target interpolated in time, no sensor | 0.512 [0.442, 0.593] | 0.530 [0.461, 0.609] | 0.560 [0.493, 0.635] | 0.628 [0.567, 0.696] | 0.628 [0.495, 0.798], 12 |

Coverage of central 90% intervals in percent for 0, 3, 6, 9 lost sensors: UPT 81, 79, 77, 72; matched 79, 77, 74, 68; UPT with memory 82, 82, 82, 81; matched with memory 81, 81, 81, 80; UPT, memory columns always used 81, 81, 81, 79; matched, memory columns always used 81, 81, 81, 80; target interpolated in time, no sensor 67, 67, 67, 67.

### Outcome of the comparison with TabICLv2 on the twelve networks, 27 December 2026, 00:28 (IST)

176 windows in 60 groups. TabICLv2 is given its strongest form, a context of its own for every set of readings. **On networks that neither has seen, no difference between UPT (1.8 million weights) and TabICLv2 (28.5 million) can be shown when all failures are announced:** the intervals contain one with 0, 3, 6 and 9 lost sensors (the last one, 0.970 [0.949, 0.992], does not if the networks are the units). On development windows
of the networks on which UPT was trained it had been 18% ahead of this form with all sensors and 6% with nine lost ones; with all sensors nothing is left of that lead here. When failures are silent, UPT is more accurate than TabICLv2 with the classical detector, by 4, 6 and 9% with one, two and three faulty sensors of the learned kinds and by 5, 11 and 29% with one, three and five of the
unseen kinds. Compared with TabICLv2 that is told which readings are false, UPT that is not told shows no difference with up to three faulty sensors (intervals contain one); with five, TabICLv2 is 9% more accurate. UPT also protects TabICLv2: with its imagined rows, the error of TabICLv2 falls by 31 and 44% (three faults of the learned kinds, five of the unseen kinds), and by 9 and 27% compared with the detector.

| condition | ratio | 95% interval, groups | networks as units, better |
|---|---|---|---|
| five kinds, faulty: 0 | UPT, not told / TabICLv2, takes all readings as true | 1.018 [0.983, 1.055] | 1.004 [0.963, 1.048], 5 |
| five kinds, faulty: 0 | UPT, not told / TabICLv2 with the classical detector | 0.988 [0.957, 1.021] | 0.980 [0.943, 1.019], 8 |
| five kinds, faulty: 0 | UPT, not told / TabICLv2, told | 1.018 [0.983, 1.055] | 1.004 [0.963, 1.048], 5 |
| five kinds, faulty: 0 | UPT, not told / TabICLv2 protected by UPT | 1.004 [0.976, 1.033] | 0.993 [0.960, 1.026], 7 |
| five kinds, faulty: 0 | TabICLv2 protected by UPT / takes all readings as true | 1.014 [0.999, 1.030] | 1.012 [0.997, 1.027], 5 |
| five kinds, faulty: 0 | TabICLv2 protected by UPT / with the classical detector | 0.985 [0.968, 1.001] | 0.987 [0.967, 1.007], 8 |
| five kinds, faulty: 1 | UPT, not told / TabICLv2, takes all readings as true | 0.843 [0.785, 0.904] | 0.860 [0.786, 0.942], 10 |
| five kinds, faulty: 1 | UPT, not told / TabICLv2 with the classical detector | 0.958 [0.925, 0.992] | 0.953 [0.925, 0.982], 10 |
| five kinds, faulty: 1 | UPT, not told / TabICLv2, told | 1.028 [0.995, 1.061] | 1.014 [0.974, 1.056], 4 |
| five kinds, faulty: 2 | UPT, not told / TabICLv2, takes all readings as true | 0.758 [0.701, 0.819] | 0.772 [0.691, 0.863], 12 |
| five kinds, faulty: 2 | UPT, not told / TabICLv2 with the classical detector | 0.941 [0.908, 0.975] | 0.941 [0.902, 0.981], 9 |
| five kinds, faulty: 2 | UPT, not told / TabICLv2, told | 1.025 [0.989, 1.062] | 1.011 [0.970, 1.054], 5 |
| five kinds, faulty: 3 | UPT, not told / TabICLv2, takes all readings as true | 0.683 [0.627, 0.743] | 0.713 [0.623, 0.817], 12 |
| five kinds, faulty: 3 | UPT, not told / TabICLv2 with the classical detector | 0.908 [0.875, 0.941] | 0.908 [0.882, 0.935], 12 |
| five kinds, faulty: 3 | UPT, not told / TabICLv2, told | 1.032 [0.996, 1.069] | 1.016 [0.972, 1.061], 5 |
| five kinds, faulty: 3 | UPT, not told / TabICLv2 protected by UPT | 0.993 [0.969, 1.017] | 0.981 [0.949, 1.014], 8 |
| five kinds, faulty: 3 | TabICLv2 protected by UPT / takes all readings as true | 0.688 [0.633, 0.748] | 0.727 [0.629, 0.840], 12 |
| five kinds, faulty: 3 | TabICLv2 protected by UPT / with the classical detector | 0.914 [0.890, 0.940] | 0.926 [0.901, 0.951], 12 |
| unseen kinds, faulty: 1 | UPT, not told / TabICLv2, takes all readings as true | 0.849 [0.790, 0.913] | 0.873 [0.795, 0.959], 11 |
| unseen kinds, faulty: 1 | UPT, not told / TabICLv2 with the classical detector | 0.947 [0.914, 0.981] | 0.945 [0.914, 0.977], 11 |
| unseen kinds, faulty: 1 | UPT, not told / TabICLv2, told | 1.019 [0.983, 1.057] | 1.006 [0.965, 1.049], 5 |
| unseen kinds, faulty: 3 | UPT, not told / TabICLv2, takes all readings as true | 0.649 [0.593, 0.711] | 0.676 [0.571, 0.801], 12 |
| unseen kinds, faulty: 3 | UPT, not told / TabICLv2 with the classical detector | 0.889 [0.848, 0.932] | 0.897 [0.859, 0.936], 11 |
| unseen kinds, faulty: 3 | UPT, not told / TabICLv2, told | 1.031 [0.991, 1.073] | 1.016 [0.972, 1.062], 6 |
| unseen kinds, faulty: 5 | UPT, not told / TabICLv2, takes all readings as true | 0.550 [0.489, 0.617] | 0.590 [0.487, 0.714], 12 |
| unseen kinds, faulty: 5 | UPT, not told / TabICLv2 with the classical detector | 0.710 [0.626, 0.805] | 0.747 [0.630, 0.885], 12 |
| unseen kinds, faulty: 5 | UPT, not told / TabICLv2, told | 1.097 [1.047, 1.150] | 1.105 [1.040, 1.173], 2 |
| unseen kinds, faulty: 5 | UPT, not told / TabICLv2 protected by UPT | 0.974 [0.947, 1.002] | 0.969 [0.942, 0.997], 8 |
| unseen kinds, faulty: 5 | TabICLv2 protected by UPT / takes all readings as true | 0.565 [0.503, 0.633] | 0.608 [0.499, 0.741], 12 |
| unseen kinds, faulty: 5 | TabICLv2 protected by UPT / with the classical detector | 0.729 [0.645, 0.824] | 0.770 [0.648, 0.915], 11 |
| announced, lost: 3 | UPT / TabICLv2, both told | 1.010 [0.960, 1.062] | 0.998 [0.927, 1.074], 7 |
| announced, lost: 3 | two matched transformers / TabICLv2, told | 1.006 [0.953, 1.061] | 0.986 [0.917, 1.061], 8 |
| announced, lost: 6 | UPT / TabICLv2, both told | 1.017 [0.969, 1.067] | 0.998 [0.927, 1.073], 6 |
| announced, lost: 6 | two matched transformers / TabICLv2, told | 1.035 [0.981, 1.091] | 1.014 [0.944, 1.088], 5 |
| announced, lost: 9 | UPT / TabICLv2, both told | 0.969 [0.929, 1.010] | 0.970 [0.949, 0.992], 10 |
| announced, lost: 9 | two matched transformers / TabICLv2, told | 1.004 [0.960, 1.050] | 0.998 [0.973, 1.024], 8 |

### Planned on 27 December 2026, 00:33 (IST), before any of the scores described here existed

10. *TabPFN-3.5 on the twelve networks* (`tabpfn_third.py`). Since its licence key has been renewed, the strongest general model for tables at hand can be asked on networks that neither it nor UPT has seen. Reports, lost sensors, faults and UPT's scores are those of parts A to C and of item 3; TabPFN-3.5 runs with the settings of
    the earlier tests. No score of TabPFN-3.5 on these networks exists yet.

    *Systems.* TabPFN-3.5 in its strongest form: with all sensors it is fitted, in context, to the calibration rows of the window. For announced failures it gets a context of its own for the report, from which the lost sensors are left out; with silent faults the sensors that the classical detector drops are left out. UPT as in parts
    A to C. And *UPT with TabPFN-3.5 as its reader*: half the answer of the written density and half the mean answer of TabPFN-3.5 to 16 complete rows per report, which are drawn from the density (with silent faults from its weights of all 2,048 sets of failed sensors). Theorem 4 holds for any reader; nothing is trained or chosen for this one.

    *Windows.* Every second window of the twelve networks, as in item 3 (708 windows, 60 groups). A context of its own needs a separate fit for every report; it is therefore built for two reports (the 1st and the 25th) of every fourth window (354 windows), and all comparisons with this form use the same reports.

    *Primary comparisons* (twelve; CRPS ratio, geometric mean over the 60 groups, t intervals at the level 1 - .05/12; "more accurate" only if the whole interval lies below one): UPT with TabPFN-3.5 as its reader, and UPT, each against TabPFN-3.5 in its strongest form, with 0, 3, 6 and 9 lost sensors, three silent faults of the kinds of part B and five
    silent faults of the unseen kinds.
    *Hypotheses:* (a) UPT with TabPFN-3.5 as its reader is more accurate than TabPFN-3.5 in all six conditions. (b) UPT is more accurate with silent faults. For UPT with announced failures no lead is expected, because TabICLv2 was level with it on these networks. Everything is reported, whatever it shows.
    *Secondary* (95% intervals): the form in which lost readings are marked as missing in the common context, on all reports; TabPFN-3.5 that takes all readings as true or is told; its answers to the imagined rows alone; the two matched transformers against TabPFN-3.5; coverage; no fault with the silent mode (the cost of the protection).

    *Seen before.* 32 development windows of four networks on which UPT's writer was trained, so that they favour it. The own contexts were 5 to 6% better than readings marked as missing (3, 6 and 9 lost sensors, intervals contain one), which is why they are the opponent. UPT with TabPFN-3.5 as its reader had .92, .92, .92 and .86 times the
    error of TabPFN-3.5 with readings marked as missing (0, 3, 6 and 9 lost), and .89 and .86 times that of TabPFN-3.5 with the detector (three known and five unseen faults). The program was then changed to the numbers of windows and reports above and tried with a made-up model in place of TabPFN-3.5.

11. *A sharper certificate from the same event* (`lattice.py`). With probability at least 1 - 2a, the intervals C_S of part D hold for all 2,048 sets S of sensors at once (Theorem 6 (a)). On this event the target lies in C_R for every subset R of the sensors that have arrived. The intersection of these intervals therefore has the same guarantee for all sets at
    once, and it is never longer than C_S. If it is empty, which happens with probability at most 2a, C_S is given. Nothing else changes: same density, same thresholds, no new assumption.

    *Test.* The windows of the twelve networks that part D did not use (702 windows, those with at least 39 complete calibration rows, two complete reports each), a = .05 and .1. (a) The share of reports whose target is covered under all 2,048 sets at once has to be at least 90 and 80%; the statement would be contradicted if a 95% interval lay below. For the intersection
    and for the C_S this is the same event, so (a) repeats part D on new windows. (b) Length of the intersection relative to C_S and to the ordinary interval with 0, 3, 6 and 9 lost sensors (descriptive, 95% intervals over the groups); reports without a finite interval are left out of the ratios and counted.
    *Seen before:* 72 development windows (four networks, writer trained without them). All sets at once were covered in 96 and 91% of the reports; the intersection was .76, .81, .87 and .94 times as long as C_S with 0, 3, 6 and 9 lost sensors (a = .05), and .69, .79, .84 and .92 times (a = .1). For silent failures the same idea brought no clear gain; the rule of part D stays.

### Outcome of item 11 (a sharper certificate from the same event), 27 December 2026, 00:48 (IST)

575 of the 702 windows have at least 39 complete calibration rows and two complete reports (60 groups, 1,150 reports). **(a) is met:** the target is covered under all 2,048 sets of sensors at once in 94.1 [92.6, 95.7]% of the reports for a = .05 (guarantee 90%) and in 87.4 [85.1, 89.8]% for a = .1 (guarantee 80%).
For the intersections, this is the same event, and the program finds the same reports. **(b) The intersections are shorter than the certified intervals C_S at the same guarantee:** by 25, 20, 13 and 6% with 0, 3, 6 and 9 lost sensors for a = .05, and by 33, 25, 16 and 8% for a = .1. They are empty in 0.3 and 1.2% of the reports (at most 10 and 20% are
possible); C_S is given there. Every report has a finite interval. The gain is largest where most sensors work, because more subsets have a say.

| a | lost sensors | length C_S / ordinary | length intersection / ordinary | length intersection / C_S | covered (%), ordinary / C_S / intersection |
|---|---|---|---|---|---|
| 0.05 | 0 | 2.080 [1.937, 2.234] | 1.558 [1.442, 1.683] | 0.749 [0.735, 0.763] | 94.8 / 98.9 / 94.6 |
| 0.05 | 3 | 2.105 [1.965, 2.254] | 1.690 [1.573, 1.817] | 0.803 [0.791, 0.816] | 95.1 / 98.8 / 96.3 |
| 0.05 | 6 | 2.122 [1.984, 2.271] | 1.839 [1.709, 1.979] | 0.866 [0.846, 0.887] | 94.4 / 99.0 / 97.3 |
| 0.05 | 9 | 2.152 [2.010, 2.304] | 2.018 [1.884, 2.162] | 0.938 [0.928, 0.948] | 94.4 / 99.1 / 98.4 |
| 0.1 | 0 | 2.120 [1.993, 2.254] | 1.421 [1.327, 1.521] | 0.670 [0.652, 0.689] | 90.0 / 97.7 / 88.5 |
| 0.1 | 3 | 2.147 [2.014, 2.290] | 1.612 [1.515, 1.715] | 0.751 [0.736, 0.765] | 90.3 / 98.1 / 93.5 |
| 0.1 | 6 | 2.184 [2.056, 2.320] | 1.836 [1.732, 1.947] | 0.841 [0.830, 0.852] | 89.5 / 98.1 / 96.1 |
| 0.1 | 9 | 2.236 [2.114, 2.365] | 2.061 [1.942, 2.188] | 0.922 [0.902, 0.942] | 89.9 / 98.7 / 97.8 |

The table averages the logarithms of the lengths of the single reports. Part D compares mean lengths per window; with this measure, the intersection is .756, .804, .860 and .926 times as long as C_S for a = .05 (C_S / ordinary 1.81 to 1.87, part D: 1.76 to 1.82), and .674, .744, .828 and .917 times for a = .1. `check_added.py` repeats shares and lengths
from the single scores and confirms that no intersection is longer than its C_S and that no window of part D was used again.

### After item 9: no second design for changing conditions, 27 December 2026, 00:48 (IST)

The plan after the failure of item 9 was to look for an improvement on development windows only, and to test it once on windows that item 9 did not use. One idea was tried: UPT's reader has never seen a false reading, its opponent has been trained on them, so UPT's reader was replaced by, or averaged with, one of the opponent's networks (on the raw table, on trusted calibration
rows, on imagined rows; 12 combinations). On 104 development windows with the calibration first, the present design had .98, .86 and .92 times the opponent's error (no failure, three known faults, five unseen ones) with stand-ins that had not been trained on these four networks, and .97, .90 and .89 times with the final networks. No combination was better by more than one
percent in more than one of the three conditions. The weakness seen on the twelve networks does not show on the development windows, and a change that is chosen with the test windows would prove nothing. So there is no second design and no second test: under conditions that change after the calibration, with failures at any time, no lead over transformers trained for this situation is claimed.

### Outcome of item 10 (TabPFN-3.5 on the twelve networks), 27 December 2026, 00:54 (IST)

708 windows in 60 groups, scored once from 00:35 to 00:50; contexts of their own for two reports in each of 354 windows. **None of the twelve planned comparisons shows a lead, so both hypotheses failed.** (a) UPT with TabPFN-3.5 as its reader is not more accurate than TabPFN-3.5 in its strongest form in any of the six conditions. (b) UPT itself is not more accurate with silent faults,
either; the intervals of these two comparisons are wide (708 reports). **With all sensors, TabPFN-3.5 is more accurate than UPT:** the error of UPT is 2.7% higher, and the whole strict interval lies above one. With announced failures, the error of UPT is 5, 5 and 3% higher than that of TabPFN-3.5 with a context of its own for every report (the strict intervals contain one,
the 95% intervals for three and six lost sensors do not). The two matched transformers are in the same place as UPT. TabPFN-3.5 has about 120 times as many weights as UPT.

| system / TabPFN-3.5 in its strongest form | condition | ratio [99.58% interval] | better groups | networks as units, better |
|---|---|---|---|---|
| UPT with TabPFN-3.5 as its reader | all sensors | 0.993 [0.981, 1.006] | 36 of 60 | 0.992 [0.981, 1.003], 7 |
| UPT with TabPFN-3.5 as its reader | 3 lost | 1.043 [0.979, 1.110] | 31 of 60 | 1.031 [0.981, 1.084], 7 |
| UPT with TabPFN-3.5 as its reader | 6 lost | 1.045 [0.998, 1.094] | 21 of 60 | 1.035 [1.001, 1.070], 3 |
| UPT with TabPFN-3.5 as its reader | 9 lost | 1.042 [0.984, 1.104] | 22 of 60 | 1.036 [0.994, 1.079], 5 |
| UPT with TabPFN-3.5 as its reader | 3 silent faults, learned kinds | 0.982 [0.922, 1.046] | 36 of 60 | 0.988 [0.952, 1.025], 7 |
| UPT with TabPFN-3.5 as its reader | 5 silent faults, unseen kinds | 0.936 [0.847, 1.035] | 38 of 60 | 0.946 [0.879, 1.019], 8 |
| UPT | all sensors | 1.027 [1.003, 1.053] | 20 of 60 | 1.019 [0.994, 1.045], 4 |
| UPT | 3 lost | 1.054 [0.976, 1.137] | 29 of 60 | 1.036 [0.977, 1.097], 5 |
| UPT | 6 lost | 1.047 [0.996, 1.101] | 21 of 60 | 1.037 [1.000, 1.076], 3 |
| UPT | 9 lost | 1.032 [0.976, 1.092] | 22 of 60 | 1.028 [0.985, 1.074], 4 |
| UPT | 3 silent faults, learned kinds | 0.994 [0.924, 1.070] | 33 of 60 | 0.989 [0.946, 1.035], 6 |
| UPT | 5 silent faults, unseen kinds | 0.962 [0.862, 1.074] | 33 of 60 | 0.960 [0.875, 1.053], 6 |

Secondary results (95% intervals), all 48 reports of 708 windows if nothing else is said:

| condition | ratio | groups | networks as units, better |
|---|---|---|---|
| 3 lost | UPT / TabPFN-3.5, told | 0.960 [0.945, 0.976] | 0.965 [0.948, 0.983], 11 |
| 6 lost | UPT / TabPFN-3.5, told | 0.846 [0.820, 0.874] | 0.870 [0.817, 0.926], 12 |
| 9 lost | UPT / TabPFN-3.5, told | 0.783 [0.749, 0.819] | 0.815 [0.738, 0.900], 12 |
| all sensors | two matched transformers / TabPFN-3.5, told | 1.028 [1.011, 1.047] | 1.019 [0.991, 1.048], 4 |
| 3 lost | two matched transformers / TabPFN-3.5, own context, reports with an own context | 1.042 [0.987, 1.101] | 1.023 [0.972, 1.077], 5 |
| 6 lost | two matched transformers / TabPFN-3.5, own context, reports with an own context | 1.048 [1.003, 1.096] | 1.039 [0.987, 1.093], 4 |
| 9 lost | two matched transformers / TabPFN-3.5, own context, reports with an own context | 1.079 [1.037, 1.123] | 1.058 [1.013, 1.105], 2 |
| 3 lost | TabPFN-3.5, own context / TabPFN-3.5, told, reports with an own context | 0.882 [0.841, 0.925] | 0.906 [0.843, 0.973], 10 |
| 6 lost | TabPFN-3.5, own context / TabPFN-3.5, told, reports with an own context | 0.766 [0.715, 0.822] | 0.808 [0.720, 0.907], 12 |
| 9 lost | TabPFN-3.5, own context / TabPFN-3.5, told, reports with an own context | 0.719 [0.656, 0.788] | 0.768 [0.654, 0.902], 11 |
| no fault, silent mode | UPT / TabPFN-3.5, takes all readings as true | 1.038 [1.021, 1.055] | 1.029 [1.005, 1.054], 2 |
| no fault, silent mode | UPT / TabPFN-3.5 with the detector | 1.006 [0.990, 1.023] | 1.003 [0.976, 1.031], 7 |
| 3 silent faults, learned kinds | UPT / TabPFN-3.5, takes all readings as true | 0.747 [0.704, 0.791] | 0.772 [0.687, 0.867], 12 |
| 3 silent faults, learned kinds | UPT / TabPFN-3.5 with the detector | 0.918 [0.898, 0.938] | 0.926 [0.902, 0.951], 12 |
| 3 silent faults, learned kinds | UPT / TabPFN-3.5, told | 1.020 [1.005, 1.036] | 1.015 [0.995, 1.036], 4 |
| 5 silent faults, unseen kinds | UPT / TabPFN-3.5, takes all readings as true | 0.603 [0.550, 0.662] | 0.643 [0.534, 0.776], 12 |
| 5 silent faults, unseen kinds | UPT / TabPFN-3.5 with the detector | 0.770 [0.721, 0.822] | 0.807 [0.727, 0.895], 12 |
| 5 silent faults, unseen kinds | UPT / TabPFN-3.5, told | 1.031 [1.009, 1.053] | 1.037 [1.008, 1.067], 3 |
| 3 silent faults, learned kinds | TabPFN-3.5 protected by UPT / TabPFN-3.5, takes all readings as true | 0.742 [0.699, 0.788] | 0.772 [0.682, 0.874], 12 |
| 3 silent faults, learned kinds | TabPFN-3.5 protected by UPT / TabPFN-3.5 with the detector | 0.912 [0.892, 0.933] | 0.926 [0.897, 0.957], 12 |
| 5 silent faults, unseen kinds | TabPFN-3.5 protected by UPT / TabPFN-3.5, takes all readings as true | 0.604 [0.550, 0.664] | 0.646 [0.532, 0.784], 12 |
| 5 silent faults, unseen kinds | TabPFN-3.5 protected by UPT / TabPFN-3.5 with the detector | 0.771 [0.722, 0.823] | 0.810 [0.725, 0.905], 12 |
| 3 silent faults, learned kinds | TabPFN-3.5, own context / TabPFN-3.5 with the detector, reports with an own context | 0.975 [0.955, 0.995] | 0.979 [0.959, 0.999], 9 |
| 5 silent faults, unseen kinds | TabPFN-3.5, own context / TabPFN-3.5 with the detector, reports with an own context | 0.980 [0.949, 1.011] | 0.987 [0.958, 1.016], 6 |
| all sensors | UPT with TabPFN-3.5 as its reader / UPT | 0.967 [0.957, 0.976] | 0.973 [0.957, 0.990], 11 |
| 3 lost | UPT with TabPFN-3.5 as its reader / UPT | 0.979 [0.972, 0.985] | 0.983 [0.972, 0.994], 10 |
| 6 lost | UPT with TabPFN-3.5 as its reader / UPT | 0.990 [0.986, 0.994] | 0.993 [0.987, 0.999], 8 |
| 9 lost | UPT with TabPFN-3.5 as its reader / UPT | 0.999 [0.998, 1.001] | 1.000 [0.998, 1.002], 5 |
| 3 silent faults, learned kinds | UPT with TabPFN-3.5 as its reader / UPT | 0.978 [0.971, 0.985] | 0.983 [0.971, 0.995], 10 |
| 5 silent faults, unseen kinds | UPT with TabPFN-3.5 as its reader / UPT | 0.982 [0.976, 0.989] | 0.985 [0.975, 0.996], 12 |

* *What form matters.* If lost readings are only marked as missing in the common context, TabPFN-3.5 falls 4, 15 and 22% behind UPT with 3, 6 and 9 lost sensors. A context of its own for every report repairs this. The comparison B of the second test (above) used the marked form, so its lead with lost sensors (7, 9 and 14%) is partly due to this form; the lead of 6% with all sensors is not.
* *Silent faults.* On all 48 reports, the error of UPT is 8% lower than that of TabPFN-3.5 with the classical detector for three faults of the learned kinds and 23% lower for five of the unseen kinds, on 12 of 12 networks in both cases. In its strongest form, TabPFN-3.5 was asked on the 1st and the 25th report only. This was a poor choice for silent faults, because every fault begins at a random
  report: hardly any has begun before the first one, and about half before the 25th.
* *Protection.* With the rows that UPT imagines, the error of TabPFN-3.5 falls by 26 and 40% compared with taking all readings as true, and by 9 and 23% compared with the detector. With TabPFN-3.5 as its reader, the error of UPT is 3, 2, 1 and 0% lower with 0, 3, 6 and 9 lost sensors, and 2% lower with silent faults.
* *Coverage of the central 90% interval* with 0, 3, 6 and 9 lost sensors: UPT 92, 92, 93, 93%, TabPFN-3.5 90, 95, 97, 97% with marked readings.
* *Checks.* `check_added.py` repeats the twelve comparisons from the single scores. UPT's density was computed again next to TabPFN-3.5; its scores agree with the stored ones (median difference of a window below 1e-6, largest .4%).

### Added after the outcome of item 10 had been read, 27 December 2026, 00:54 (IST), before any of the scores described here existed

TabPFN-3.5 gets a context of its own on more reports with silent faults (`tabpfn_third.py --silent`): every eighth report from the 5th to the 45th, evenly spread over the window, in the same 354 windows, for three faults of the learned kinds and five of the unseen kinds; the sensors that the classical detector drops are left out of the context, as before. Two comparisons, UPT / TabPFN-3.5 in this
form on these 2,124 reports, with 97.5% intervals. They were added with the other results in view and are no preregistered test; they are reported whatever they show. As a check, one report of every part that has been answered before is answered again.

### Outcome of the added check, 27 December 2026, 01:04 (IST)

354 windows in 60 groups, 2,124 reports with a context of their own; ratios of the CRPS with 97.5% intervals over the groups:

| condition | UPT / TabPFN-3.5, own context | groups better | networks as units, better |
|---|---|---|---|
| 3 silent faults, learned kinds | 0.942 [0.894, 0.993] | 37 of 60 | 0.953 [0.903, 1.005], 9 |
| 5 silent faults, unseen kinds | 0.734 [0.662, 0.814] | 52 of 60 | 0.776 [0.675, 0.893], 12 |

With silent faults, UPT is thus more accurate than TabPFN-3.5 in its strongest form as well: its error is 6% lower for three faults of the learned kinds and 27% lower for five of the unseen kinds. The two reports per window of item 10 had not shown this: hardly any fault had begun before the first of them, and about half before the second. These two comparisons were planned after the results of item 10 had been seen, and they are
labelled as added wherever they are reported. Item 10 stays as it is: none of its twelve planned comparisons showed a lead.

Further ratios (95% intervals) on the same reports, relative to TabPFN-3.5 with a context of its own, for three faults of the learned and five of the unseen kinds: TabPFN-3.5 with the rows that UPT imagines 0.939 [0.906, 0.973] and 0.747 [0.684, 0.816]; UPT with TabPFN-3.5 as its reader 0.917 [0.879, 0.956] and 0.724 [0.663, 0.792]; TabPFN-3.5 with the detector and the common context
1.025 [1.006, 1.044] and 1.001 [0.974, 1.029]; two matched transformers with the detector 0.998 [0.969, 1.028] and 0.995 [0.963, 1.028]; two matched transformers trained on faults 1.014 [0.975, 1.054] and 0.939 [0.873, 1.009].

*Checks.* 288 scores that item 10 already contains (12 reports per network and condition) were computed again; the largest difference is .0004 standard deviations. `check_added.py` computes both comparisons a second time from the single scores with the same result; with one network left out, the ratios lie between .928 and .964 and between .720 and .784; if whole groups are exchanged at random, P is .010 and .00005.

### Planned on 27 December 2026, 01:51 (IST), before any system had answered a report of the winters named here: real failures in a national network

12. *Real silent failures at scale: the snow stations of the western United States* (`snow.py`). The faults of parts B and C and of item 3 are artificial, and the laboratory shows one kind of real failure in one building. The Snow Telemetry network (919 automatic stations in 13 states, Natural Resources Conservation Service) keeps every daily value twice: as the station
    sent it, and as its experts left it after their review. Here a reading is false if it passed the automatic check although the experts changed it by more than half a standard deviation of the values of its station in this winter. Kinds, sizes and times of these failures were chosen by nobody.

    *Task: review by lot.* The experts check 48 days of a winter (1 December to 30 April), drawn at random from the days on which all twelve stations sent a reading that passed the automatic check. For all other days, the value at one station is estimated from the readings of eleven others as they were sent; these are the stations with the largest correlation in the three
    winters before. The draw makes the checked days exchangeable with the other days of this kind, whatever the weather, the stations and the failures were. The guarantee of Theorem 6 for the average over these days therefore holds by design. Readings that the automatic check had marked are missing for every system.

    *Runs.* The winters 2023/24, 2024/25 and 2025/26, up to 300 stations per winter for snow depth and for the water equivalent of the snow and 100 for the air temperature, in a random order with fixed seeds: 860, 900 and 300 runs. No network, setting or constant is changed for these data; all systems are those of part B: UPT, which is told nothing, and two matched
    transformers that are told the false readings, that trust all readings, that were trained on the five kinds of artificial faults, or that receive the readings which the classical detector keeps. Further, a linear regression on the readings of the detector and the interpolation in time of the target's own checked values.

    *Primary comparisons* (depth and water equivalent together; reports on which the target's own reading is true; CRPS ratio, geometric mean over the groups of quantity, winter and state, t intervals at the level 1 - .05/5; "more accurate" only if the whole interval lies below one, "as good as" only if its upper end is at most 1.02):
    (a) UPT against the transformers that trust all readings, reports with at least one false input: a lead is expected. (b) UPT against the transformers with the detector, all reports: a lead is expected. (c) UPT against the transformers that are told, all reports: as good as. (d) UPT against the transformers trained on faults, reports with at least one false input: no lead is
    expected. (e) Certified intervals that allow for one false input (a = .05), every third run, four days each, drawn at random from the days of the lot's kind: at least 90% of the targets have to lie inside; the theorem would be contradicted if the interval lay below 90%.

    *Secondary* (95% intervals, descriptive): the other combinations of system, quantity and number of false inputs; air temperature (no gain over trusting is expected, because whole groups of stations are shifted by one day there at the same time); the interpolation in time, compared by the mean absolute error; shares of recognized readings and false alarms; coverage;
    certified intervals for no and for two false inputs, for a = .1, and on days with false inputs; only targets whose final value is already approved (72 and 62% in the last two winters, the others are provisional). *Repair of the record:* the target's own reading is compared with the answer. If it is false with the chance f, the repaired value is the median of the law that puts 1 - f on
    this reading and spreads f over the answer. A smaller mean error than that of the raw record is expected for the depth, but not for the water equivalent, where false readings are rarer than false alarms.

    *Seen before.* The numbers of false readings and pictures of single failures in all ten winters since 2016/17, because the test was designed from them. No system has answered a report of the last three winters. Development used the winters 2019/20 to 2022/23. A calibration on earlier winters failed for every system and was given up; what the checked days say about the raw
    readings of every station brought no gain; the rule of the repair was changed once (before: the median of the answer for every reading that was called false). Two runs of the program on these winters, with 240 and 300 runs for depth and water equivalent, gave (99% intervals): (a) .78 [.66, .92] and .70 [.58, .84]; (b) .96 [.94, .99] and .93 [.89, .97]; (c) 1.00 [.97, 1.03]
    and 1.00 [.96, 1.03]; (d) .98 [.89, 1.08] and .99 [.93, 1.05]; (e) 98.6 and 99.0%. The mean error of the repaired record was .48 times that of the raw one for the depth and 1.36 times for the water equivalent (second run). Everything is reported, whatever it shows.

### Outcome of item 12 (snow stations of the western United States), 27 December 2026, 10:45 (IST)

The plan was published at 01:51, the data were downloaded from 01:52 to 01:56, and all 2,060 runs (860 depth, 900 water equivalent, 300 air temperature) were scored once; the scoring was finished at 02:44. Nothing was changed in between. **Three expectations are met, one is missed, and one comparison is better than expected.**

* (a) **Met.** On reports with at least one false input, the error of UPT is 26% lower than that of the transformers that trust all readings: 0.743 [0.659, 0.836] (99% interval, 63 of 74 groups).
* (b) **Met.** Over all reports it is 4% lower than that of the transformers with the classical detector: 0.956 [0.919, 0.995] (64 of 76 groups).
* (c) **Not met.** Over all reports UPT, which is told nothing, has 1.040 [0.998, 1.083] times the error of the transformers that are told every false reading; the upper end is above the limit of 1.02. A few groups cause most of this (median of the groups 1.004; with the same weight for every run 1.014). The same distance is seen on reports without any false input, so it does not come from failures that were missed.
* (d) **Better than expected.** On reports with a false input, the error of UPT is 5% lower than that of the transformers trained on artificial faults: 0.948 [0.903, 0.995] (49 of 74 groups). No lead had been expected. Over all reports there is none (1.000).
* (e) **Met.** The certified intervals that allow for one false input (a = .05) contain 99.2 [98.7, 99.6]% of the targets on random days (guarantee 90%), at 1.44 times the length of the ordinary interval. The ordinary interval covers 96.7% on these days, because false inputs are rare there (9% of the days).

CRPS ratios, geometric mean over the groups of quantity, winter and state, 95% intervals:

| reports | runs, groups, reports | UPT / trust all readings | UPT / trained on artificial faults | UPT / with the classical detector | UPT / told every false reading | UPT / linear regression with the detector | UPT / interpolation in time (mean absolute error) |
|---|---|---|---|---|---|---|---|
| snow, with a false input | 961, 74, 12889 | 0.743 [0.679, 0.812] | 0.948 [0.914, 0.983] | 0.971 [0.938, 1.005] | 1.046 [1.015, 1.078] | 0.539 [0.503, 0.577] | 0.891 [0.699, 1.135] |
| one false input | 961, 74, 11252 | 0.750 [0.686, 0.819] | 0.948 [0.914, 0.983] | 0.971 [0.938, 1.007] | 1.051 [1.024, 1.079] | 0.543 [0.508, 0.581] | 0.882 [0.690, 1.129] |
| two | 176, 50, 1353 | 0.686 [0.554, 0.850] | 0.941 [0.888, 0.997] | 0.914 [0.862, 0.970] | 1.039 [0.947, 1.139] | 0.445 [0.366, 0.542] | 1.143 [0.699, 1.870] |
| three or more | 47, 24, 284 | 0.647 [0.423, 0.989] | 1.058 [0.853, 1.311] | 1.059 [0.877, 1.280] | 1.115 [0.905, 1.374] | 0.461 [0.293, 0.725] | 1.359 [0.307, 6.021] |
| no false input | 1755, 76, 157329 | 1.046 [1.010, 1.084] | 1.010 [0.984, 1.036] | 0.971 [0.927, 1.018] | 1.046 [1.010, 1.084] | 0.570 [0.532, 0.610] | 0.651 [0.601, 0.706] |
| snow, all reports | 1759, 76, 170218 | 1.007 [0.973, 1.041] | 1.000 [0.978, 1.022] | 0.956 [0.928, 0.986] | 1.040 [1.008, 1.072] | 0.560 [0.533, 0.589] | 0.651 [0.604, 0.701] |
| depth, with a false input | 552, 38, 6442 | 0.696 [0.614, 0.789] | 0.945 [0.891, 1.001] | 0.957 [0.903, 1.014] | 1.056 [1.007, 1.107] | 0.592 [0.540, 0.648] | 0.725 [0.594, 0.885] |
| depth, all | 860, 38, 81149 | 0.976 [0.943, 1.010] | 0.991 [0.971, 1.011] | 0.960 [0.943, 0.976] | 1.027 [1.005, 1.049] | 0.610 [0.588, 0.632] | 0.621 [0.561, 0.686] |
| water, with a false input | 409, 36, 6447 | 0.795 [0.697, 0.906] | 0.951 [0.909, 0.996] | 0.986 [0.946, 1.027] | 1.035 [0.996, 1.076] | 0.488 [0.444, 0.537] | 1.107 [0.704, 1.742] |
| water, all | 899, 38, 89069 | 1.038 [0.979, 1.101] | 1.009 [0.970, 1.050] | 0.953 [0.898, 1.011] | 1.053 [0.992, 1.117] | 0.515 [0.472, 0.563] | 0.682 [0.609, 0.764] |
| air, with a false input | 81, 16, 2065 | 0.424 [0.237, 0.760] | 0.946 [0.846, 1.057] | 0.922 [0.887, 0.957] | 1.015 [0.957, 1.075] | 0.898 [0.816, 0.989] | 0.268 [0.208, 0.345] |
| air, all | 300, 36, 30419 | 0.980 [0.963, 0.998] | 0.982 [0.976, 0.989] | 0.962 [0.956, 0.969] | 0.998 [0.980, 1.017] | 0.856 [0.840, 0.873] | 0.207 [0.184, 0.232] |

*Recognized false inputs / true ones called false:* depth and water 56% / 1.3% (detector 48% / 3.7%), air 12% / 0.2% (detector 24% / 1.8%). Coverage of the central 90% interval of UPT: 89% over all snow reports, 88% with a false input.

*Certified intervals*, coverage in percent [95% interval], length relative to k = 0, share of empty intervals in percent (mean of the runs):

| sample, false inputs at most, a | days | k = 0 | k = 1 | k = 2 |
|---|---|---|---|---|
| snow, random, any, 0.05 | 2328 | 96.6 [95.7, 97.6], 1.00, 0.0 | 99.1 [98.7, 99.6], 1.44, 0.0 | 99.6 [99.4, 100.0], 1.87, 0.0 |
| snow, random, any, 0.1 | 2328 | 92.3 [91.2, 94.1], 1.00, 0.0 | 97.6 [97.0, 98.5], 1.49, 0.0 | 99.0 [98.7, 99.6], 1.91, 0.0 |
| snow, input, any, 0.05 | 791 | 93.4 [92.1, 97.3], 1.00, 0.0 | 98.7 [97.9, 100.0], 1.43, 0.0 | 100.0 [100.0, 100.0], 1.88, 0.0 |
| snow, input, any, 0.1 | 791 | 88.3 [86.7, 93.7], 1.00, 0.0 | 97.1 [95.4, 99.4], 1.48, 0.0 | 98.4 [97.8, 100.0], 1.94, 0.0 |
| air, random, any, 0.05 | 364 | 94.8 [91.4, 97.2], 1.00, 0.0 | 99.5 [99.0, 100.0], 1.49, 0.3 | 99.7 [99.4, 100.0], 1.91, 0.3 |
| air, random, any, 0.1 | 364 | 92.0 [85.9, 96.7], 1.00, 0.0 | 97.5 [95.5, 99.6], 1.50, 0.3 | 99.7 [99.4, 100.0], 1.94, 0.3 |
| air, input, any, 0.05 | 89 | 94.4 [86.6, 100.0], 1.00, 0.0 | 92.7 [74.1, 100.0], 1.40, 7.3 | 99.2 [98.1, 100.0], 1.75, 0.8 |
| air, input, any, 0.1 | 89 | 93.5 [86.0, 100.0], 1.00, 0.0 | 91.1 [72.8, 100.0], 1.46, 7.3 | 99.2 [98.1, 100.0], 1.88, 0.8 |

*Repair of the record.* **The expected gain for the depth is not shown.** The mean error of the repaired record is 0.65 [0.36, 1.15] times that of the raw one; the interval contains one. The number of wrong values does not fall: 1.45 [0.89, 2.40] for the depth and 1.38 [0.97, 2.00] for the water equivalent, whose mean error is 1.11 [0.73, 1.64] times that of the raw record. False readings are too rare (1%) for a rule that calls 1.3% of the true ones false. UPT is no tool for the automatic repair of this record.

*Air temperature.* The error is lower than with trust on reports with a false input (0.424 [0.237, 0.760]), which had not been expected; over all reports the difference is 2%.

*Checks* (`check_snow.py`, written after the scoring). A second computation from the single scores gives the same ratios, intervals and certified shares, and every false reading was found again in the published data. Without one winter, one state or one quantity, the ratios lie between 0.666 and 0.813 (a), 0.938 and 0.968 (b), 1.024 and 1.055 (c), 0.910 and 0.983 (d).
Exchanging whole groups at random gives P = 0.00005, 0.0012, 0.0015 and 0.0041. Only targets with an approved final value (95% intervals): (a) 0.787 [0.724, 0.857], (b) 0.952 [0.922, 0.982], (c) 1.021 [0.996, 1.047], (d) 0.969 [0.934, 1.005]; the lead in (d) is then no longer shown.


### Planned on 27 December 2026, 21:48 (IST), before any reading of the days of this test had been downloaded: a fourth test against TabPFN-3.5 with a time column

13. *A fourth test on seven networks that no part of this study has used* (`fetch_fourth.py`, `fourth.py`, `score_fourth.py`, `check_fourth.py`). In item 10, TabPFN-3.5 did not know the instant of a row. Given the hours since the start of the window as one more column, it is more accurate than the UPT of the paper on the windows of the twelve networks of the third test (which serve as development data since 27 December 2026) when the calibration rows lie between the reports or only past data may be used, though not with the calibration first (UPT of the paper / TabPFN-3.5 with time, ratio of the mean CRPS per network, geometric mean over the networks, no lost sensor: 1.078 between the reports, 1.118 with past data only on 177 windows, 0.857 with the calibration first). Since then UPT has a clock. The density network and the readers know the instant of every row, so the density is Q(y, x | t) and every theorem holds given t (`clock.py`, `clockjoint.py`). The readers contain an exact Gaussian process over the surviving sensors and time, whose kernels are weighted by their evidence (`kriging.py`, `bank.py`). All networks are trained on an atlas of 330 networks from public archives (`data_snapshots/atlas`, `train_clock.py`), none of which is used here or was used in a test. The comparisons on the development windows are those of `dev_clock.py`.

   *Networks* (`fetch_fourth.py`; stations of the first part, grid, length of a window): river and lake levels in Ireland (Office of Public Works; 240 stations; 30 minutes; three days), river levels in France (Hub'eau; 204; 30 minutes; three days), river flow in the Wellington region of New Zealand (Greater Wellington; 47; 30 minutes; three days), air temperature in Singapore (National Environment Agency; 17; 30 minutes; three days), soil moisture at 5 cm in the United States (SCAN, NRCS; 190; one hour; seven days), fine particles in Finland (Finnish Meteorological Institute; 55; one hour; seven days), air temperature in Switzerland (MeteoSwiss; 146; one hour; seven days). None of these services and none of their stations has been used for training, for development or in an earlier test. The days on which stations and inputs are chosen (29 November to 5 December 2026) were downloaded on 27 December between 16:09 and 16:14 UTC and pushed before this plan (commit 532dc1f). The days of the test, 6 to 26 December 2026, are downloaded only after this plan has been pushed.

   *Windows* (`fourth.py`, the rules of `third.py`): 24 targets per network (Singapore: its 17 stations), each with the eleven most correlated other sensors as inputs, a sensor that repeats more than half of the target's readings being left out; windows of three days (every 30 minutes) or seven days (every hour) with 48 calibration rows and 48 reports at random instants at which the target was measured. Groups: network and period (seven periods of three days, three of seven days).

   *Designs* (`score_fourth.py`): (a) calibration rows and reports at random instants (every window); (b) calibration first: the same 96 instants of every second window in the order of time; (c) past data only: the 96 instants of every fourth window in the order of time, each report predicted from the 48 instants just before it, sliding by eight rows (a window whose 48 calibration targets show fewer than five values is left out). Lost sensors: 0, 3, 6 and 9 of the inputs present at a report, nested random masks (`evaluate.py`, seed 4242).

   *Rival*: TabPFN-3.5 (eight estimators, random state 0, on processors) with the hours since the start of the window as a twelfth column of calibration rows and reports; missing readings stay missing. Its distribution of bars is turned into a mixture of 256 Gaussians (`tabpfn_second.grouped`), as in the earlier tests.

   *UPT*, chosen by the rule below before UPT has answered any report of this test, from these candidates (weights of the pool; experts in `clock_weights`, SHA-256 in `clock_weights/SHA256SUMS`): (A) the readers K, P1 and P2 (2/12 each), the density network (3/12) and the bank of 32 kernels (3/12); (B) as (A) with the larger reader R1 trained on Colab (2.9 million parameters, `colab/upt_reader.ipynb`) as a fourth reader: K, P1, P2 and R1 1/8 each, density network 2/8, bank 2/8; (C) R1 (1/2), density network (1/4), bank (1/4). *Rule*: the smallest mean, over the twelve conditions of the development windows (three designs and four numbers of lost sensors; 154, 114 and 598 windows of the twelve networks of the third test), of the logarithm of the CRPS ratio to TabPFN-3.5 with time (ratio of the mean CRPS per network, geometric mean over the networks). Candidates (B) and (C) take part only if the weights of R1 are here and their checksum is written into this file at the time of the choice. The choice and the development numbers of all candidates are written into this file before UPT answers a report of this test.

   *Statistic*: per group, the logarithm of the ratio of the mean CRPS of UPT and TabPFN-3.5 over all its reports; the mean over the groups gets a t interval at the level 1 - .05/12 (twelve comparisons). "More accurate" is said only if the whole interval lies below one, "as good as" only if its upper end is at most 1.02.

   *Expectation from the development windows* (candidate A; 0, 3, 6, 9 lost sensors): (a) 0.955, 0.915, 0.830, 0.678; (b) 0.792, 0.785, 0.768, 0.762; (c) 0.968, 0.945, 0.885, 0.777. With past data only and no or three lost sensors, the lead lies within the uncertainty of the development windows (95% intervals 0.922 to 1.019 and 0.895 to 1.001); a tie there is reported as a tie.

   *Checks*: `check_fourth.py` computes the statistics a second time from the stored scores with another program. The readings of the test days, the windows and all scores are published with the outcome.

### Choice of UPT for item 13, 28 December 2026, 01:27 (IST), before UPT answered any report of the fourth test

The weights of R1 did not reach this machine: the copies in two parts that the notebook's last cell writes did not appear in the shared Drive folder, and at 01:16 the user decided to choose without R1. Candidates (B) and (C) therefore do not take part, and UPT is candidate (A): the readers K, P1 and P2 (2/12 each), the density network (3/12) and the bank of 32 kernels (3/12), with the weights in `clock_weights` (SHA-256 in `clock_weights/SHA256SUMS`, pushed with the plan at 21:50 on 27 December).

Development numbers of (A) (ratio of the mean CRPS to TabPFN-3.5 with time, geometric mean over the twelve networks; 0, 3, 6 and 9 lost sensors): calibration rows between the reports 0.955, 0.915, 0.830, 0.678; calibration first 0.792, 0.785, 0.768, 0.762; past data only 0.968, 0.945, 0.885, 0.777. Mean of the twelve logarithms -0.182 (geometric mean 0.834).

For the record, R1 alone on the same windows, as scored by the notebook on Colab after its training (23,250 steps): between the reports 0.956, 0.916, 0.828, 0.677; calibration first 0.777, 0.769, 0.741, 0.728; past data only 0.967, 0.939, 0.881, 0.776.

### Outcome of item 13 (fourth test: seven new networks, UPT with a clock against TabPFN-3.5 with a time column), 28 December 2026, 01:41 (IST)

UPT is candidate (A), scored once. CRPS ratio of UPT to TabPFN-3.5 with time: mean over the groups (network and period, 37 per design) of the logarithm of the ratio of the mean CRPS, t interval at the level 1 - .05/12; in brackets the number of groups in which UPT is better (`results/fourth/stats.json`):

| design (windows) | no lost sensor | 3 lost | 6 lost | 9 lost |
|---|---|---|---|---|
| calibration rows between the reports (823) | 0.960 [0.946, 0.973], more accurate (34) | 0.907 [0.886, 0.927], more accurate (37) | 0.807 [0.765, 0.852], more accurate (37) | 0.645 [0.579, 0.720], more accurate (37) |
| calibration first (407) | 0.906 [0.821, 1.000], as good as (26) | 0.882 [0.806, 0.966], more accurate (30) | 0.854 [0.785, 0.929], more accurate (32) | 0.815 [0.745, 0.893], more accurate (33) |
| past data only (1225) | 0.992 [0.934, 1.054], **not shown** (20) | 0.960 [0.908, 1.016], as good as (22) | 0.906 [0.850, 0.967], more accurate (29) | 0.771 [0.698, 0.851], more accurate (33) |

**UPT is more accurate than TabPFN-3.5 with time in nine of the twelve conditions.** With the calibration first and no lost sensor the upper end of the interval is 1.0004, so the lead is not shown at the planned level. With past data only, UPT and TabPFN-3.5 are level when no sensor is lost, as the development windows had made likely, and "as good as" with three lost sensors.

*Per network*, no lost sensor: between the reports all seven below one (0.92 Switzerland, 0.94 soil moisture, 0.95 Finland, 0.96 France and Singapore, 0.97 Wellington, 0.98 Ireland); calibration first from 0.66 (Switzerland) to 1.03 (France); past data only 0.90 (Switzerland, Finland), 0.97 (Ireland), 1.00 (soil moisture), 1.01 (France, Singapore), 1.06 (Wellington).

*Checks*: `check_fourth.py` gives the same ratios and intervals (largest difference 1e-16).

### Note on the wording of the outcome of item 13, 28 December 2026, 02:07 (IST)

"Level" above, for past data only and no lost sensor, means that the interval contains one while "as good as" is not shown either (upper end 1.054, above 1.02); the paper says that the test cannot tell the two systems apart there. The training of the weights in `clock_weights` is described step by step in `clock_training/README.md`, with the scripts as they were run. Nothing in the scores or the statistics has changed.
