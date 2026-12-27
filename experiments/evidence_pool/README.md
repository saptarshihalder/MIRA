# Universal Pool Transformer: one joint density for every pattern of sensor failures

Two designs were tested, each once, on windows that lie after all design decisions, and the final design a second time in twelve new sensor networks. `UPT-G` is the design of the first test (Gaussian
worlds only, windows from 10 September to 12 October 2026). `UPT` is the final design (a writer with mosaic states and a reader that
answers imagined complete rows, windows from 13 October to 23 December 2026). `PROTOCOL.md` holds the plan of the three tests with its
dated amendments; the sections on the second and the third test were pushed before their data were downloaded.

| Final design and second test | Purpose |
|---|---|
| `joint.py`, `mosaic.py` | the writer: network that writes the density (`JointNet`), exact conditioning (`predictive`), mosaic states |
| `plain.py` | the reader, and the matched transformer (one free answer per query) |
| `complete.py` | imagined readings (`fill`) and the averaged answers of the reader (`completed`) |
| `train.py` | training; `colab/remote_final.py` lists the exact commands of all networks of the paper |
| `fetch_second.py`, `second.py`, `describe_second.py` | download of the new days, the test windows, their description |
| `score_second.py`, `analyze_second.py` | the single scoring of the second test and its statistics |
| `tabpfn_second.py`, `modal_tabpfn.py` | TabPFN-3.5 on every third target of the second test (planned; carried out on 26 December 2026 with a renewed licence key, `--join` puts the parts together) |
| `check_second.py`, `exact_second.py` | second computation of the primary comparisons and further checks; the CRPS with all components of the mixtures; added after the scoring |
| `tabicl_second.py`, `modal_tabicl.py` | TabICLv2 on every third target of the second test, by itself and with imagined readings, added after the scoring |
| `variants.py`, `fill_in.py` | one reader with several writers on development windows, and how well each of them fills in lost readings; one matched transformer with twice as many blocks (`results/variants/larger`); added after the design was fixed |
| `outages.py` | failures in groups on development windows: the most informative sensors first, or a block of similar sensors; added after the scoring |
| `later.py` | queries after the calibration on development windows: the same instants in the order of time, also after further training on such windows (`train.py --later --start`, `results/later_trained`); added after the scoring |
| `weights.py`, `results/weights.json` | SHA-256 digests, sizes and settings of the trained networks, to check weights that were received from the authors |
| `readers.py` | imagined readings for a linear regression, a random forest, a Gaussian process and TabICLv2 on development windows, added after the design was fixed |
| `timing_second.py`, `example_second.py` | computing time; the example window of Figure 3 |
| `readings.py`, `imagine.py`, `density_only.py`, `critic.py`, `explore.py` | development of the final design on development windows, with the critics and the teacher signal that were left out |

| Third test: silent failures, certified intervals, new networks | Purpose |
|---|---|
| `silent.py` | answers without being told which sensors have failed: the density weighs all 2,048 sets of failed sensors, with a memory from report to report (Theorem 5) |
| `certificate.py` | intervals that hold under all failures of any cause at once, and although up to k sensors report false readings (Theorem 6) |
| `faults.py` | five kinds of silent faults that are put into the reports |
| `fetch_third.py`, `third.py` | download of twelve new sensor networks, the test windows |
| `score_third.py`, `certify.py`, `analyze_third.py` | the single scoring, the certified intervals and the statistics |
| `lab.py` | real silent failures: 54 temperature sensors in a laboratory whose batteries ran down in 2004 |
| `snow.py` | real silent failures at scale: the 919 automatic snow stations of the western United States, readings as sent against the values that the experts left after their review; download, test and statistics in one program |
| `check_snow.py` | second computation of these results from the single scores, without the functions of `snow.py`, and further checks |
| `tabpfn_third.py`, `modal_tabpfn.py` | TabPFN-3.5 on the twelve networks: alone in its strongest form, and as the reader of UPT, with announced failures and with silent faults; it needs a licence key and a graphics card |
| `lattice.py` | a sharper certificate: all intervals of `certify.py` hold at once, so their intersection over all subsets of the sensors that have arrived holds as well |
| `check_third.py`, `check_operation.py`, `check_added.py`, `check_lab.py` | second computation of the primary comparisons and of the certified shares, for failures in the reports and for failures at any time; the laboratory with systems that are told exactly which readings are false |
| `example_certificate.py` | the report of Figure 6, chosen by a rule |
| `dev_third.py`, `settings.py` | development windows for these programs, and how much the chosen numbers of the silent mode matter |
| `later_third.py` | the windows of the third test with the calibration first and all reports later; planned before any result of the third test was read |
| `unseen.py` | silent faults of six kinds that no network has seen, in 1, 3 or 5 sensors; planned before any result of the third test was read |
| `tabicl_third.py` | TabICLv2, an openly available foundation model for tables, on every eighth window of the third test: with lost sensors, with silent faults, and protected by UPT; added after the primary results had been read |
| `diagnose.py` | names the false sensors with a guaranteed rate of wrong names (Theorem 6, part (c)); planned before any result of the third test was read |
| `memory.py` | remembered readings as further sensors: UPT and the matched transformers with the past of every sensor as one more column; planned before any result of the third test was read |
| `stress.py` | fewer calibration rows, and sensors that fail already during the calibration, on development windows; added after the primary results had been read |
| `stream.py` | the silent mode over the whole window: the readings of the calibration rows are judged by the same rule of Bayes, for sensors that fail while the calibration is still running; designed on development windows after `stress.py` had shown that the lead over the fault-trained transformers is lost in this case |
| `stream_third.py` | the test of `stream.py` on the twelve networks, with calibration rows and reports in their true order of time, against transformers that were trained on exactly this situation |
| `lab_stream.py` | the same with real failures: the laboratory, calibrated anew every day while its batteries run down |
| `certify_failing.py` | certified intervals although a sensor reports false readings during the calibration as well (Theorem 6, last part) |
| `groups.py` | the silent mode for changing conditions: the hidden state also says whether the conditions are still those of the calibration, and a true reading that has parted from the others is kept apart from a false one; the calibration rows are judged from two beginnings, because the forward pass of `stream.py` alone failed in its test on the twelve networks (`stream_third.py`); designed on development windows after `lab_stream.py` had shown that UPT called true readings false on unusual days |
| `groups_third.py` | the test of `groups.py` in operation: the calibration first, reports later, failures at any time, on the twelve networks and on the relative humidity of the laboratory (`lab.py --quantity humidity`) |
| `timing_third.py` | times of the silent mode, the certified intervals and the diagnosis on one processor core |
| `train.py --silent --start` | further training of the matched transformers on silent faults (`runs/q_plain_s1`, `runs/q_plain_s2`), the rivals in the third test |
| `train.py --failing --start` | the same with failures that may begin during the calibration (`runs/w_plain_s1`, `runs/w_plain_s2`), the rivals of `stream.py` |
| `train.py --later --start` | further training on windows whose calibration comes first: UPT's writer and reader without any failure (`runs/p_joint_s1`, `runs/p_plain_s1`), and with `--failing` the opponent of `groups_third.py` (`runs/x_plain_s1`, `runs/x_plain_s2`) |
| `average.py` | one network from two: the weights before and after this further training averaged, for UPT (`runs/u_joint`, `runs/u_plain`) and its opponent (`runs/y_plain_s1`, `runs/y_plain_s2`) |

| First test | Purpose |
|---|---|
| `data.py`, `evaluate.py`, `colab/remote_score.py` | source windows, closed-form Gaussian model, reporting steps, scoring panels, scores |
| `analyze.py`, `extra.py`, `ablate.py`, `lam.py`, `timing.py`, `atlas.py` | statistics, further analyses, ablations, constant of the known inequality without a hidden state, computing time, forecast of failure costs |
| `check_results.py` | second computation of the nine primary comparisons and of all results on unseen failures without the functions of `analyze.py`, $P$ values and tests that do not assume a normal distribution |
| `exact_crps.py`, `check_precision.py`, `check_quantiles.py`, `repeats.py` | numerical checks and the analysis of repeated target values, all added after the scoring |
| `devpanel.py`, `devscore.py`, `devcomb.py` | development windows (before 10 September 2026) used to choose the designs |

| Your own data | Purpose |
|---|---|
| `clock.py`, `clockjoint.py`, `kriging.py`, `bank.py` | the networks with a clock (reader and writer know the instant of every row), the exact Gaussian process inside the readers (22 kernels) and the bank of 32 kernels in the pool |
| `clock_training/` | the training of the weights in `clock_weights` step by step, with the scripts of the first three stages as they were run, and the choice of the 32 kernels (`pick_bank.py`) |
| `train_clock.py`, `atlas_windows.py`, `fetch_atlas.py` | training of the networks with a clock on the atlas of 330 networks (`data_snapshots/atlas`, training only); runs on a processor or, with `DEVICE=cuda`, on a graphics processor; `colab/upt_reader.ipynb` trains a larger reader on Colab |
| `dev_clock.py`, `test_clock.py` | comparison with TabPFN-3.5 given the time on the development windows; checks of the exact Gaussian process and of the order of time |
| `fetch_fourth.py`, `fourth.py`, `score_fourth.py`, `check_fourth.py` | the fourth test (item 13 of `PROTOCOL.md`): seven new networks, three designs, UPT with a clock (weights in `clock_weights`) against TabPFN-3.5 with time; scores in `results/fourth` |
| `apply.py` | UPT for a table of your own, on an ordinary processor: a CSV file with 20 to 48 calibration rows and any number of reports goes in; median, 90% interval, certified interval, alarm and the probability of every reading of being false come out; with `--doubt`, readings of the calibration rows may be false as well and the conditions may change after the calibration (`groups.py`; no certified interval in this mode) |
| `example/` | an example: a temperature sensor of the laboratory, whose neighbours fail one after the other (`laboratory.csv`), and what was really measured (`laboratory_truth.csv`, not used by the program) |

    python apply.py example/laboratory.csv --target target --out answers.csv

The program needs the trained weights of the writer and the reader (`runs/g_joint_s1`, `runs/f_plain_s1`; with `--doubt` `runs/u_joint`, `runs/u_plain`). With the same random numbers it gives exactly the answers of
`score_third.py`; the example takes less than a minute. In the example the weather changes after the calibration while the batteries of the neighbours run down. The ordinary 90% interval therefore covers only 77% of the reports with a
known truth (82% with `--doubt`); the certified interval is given for 84% of them and covers 99% of these.

`python selftest.py` is the quickest check: about two minutes, no download, no trained network. A small network with random weights writes a density for a made-up table, and the answers for all 2,048 sets of sensors, the
filters over the sets of failed sensors, the hidden states and the certified intervals are compared with a second way of computing them (covariance matrices, integrals, sums over all histories). It also runs the checks of the proofs.

`theory/` holds the numerical checks of the theorems (`check_hidden.py`: Theorem 3, `imagined.py`: Theorem 4, `check_combined.py`: both together, `silent.py`: Theorem 5, `stream.py`: a stream without a healthy calibration, the price of an unknown history and that nobody can lower it for all histories, `necessity.py`: every rule with the guarantee of Theorem 6 contains such a union, `double.py`: such a guarantee against k silent failures costs as much as one against 2k announced ones, `prices.py`: what ignoring false readings costs and what not being told costs, in an example with a known law, `groups.py`: the hidden states for changing conditions) and the two experiments with a
known law.

`requirements.txt` names the package versions. `steps.sh` runs everything in order and continues after an interruption (`modal_run.py`: on a graphics card of Modal, `modal_cpu.py`: on
its processors; `modal_map.py`: many independent parts of the third test side by side on its processors; `cpu_final.py`: training without a graphics card). `results/` holds the scores of every test window, from which all numbers, tables and
figures of the paper are computed by `paper/scientific_reports/tools`. `results/second_dev/` is only a test of the scripts. `scratch/` holds
old versions of scripts and tests; nothing in it belongs to the results.
