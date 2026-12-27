# How the weights in `clock_weights` were trained

The networks with a clock were trained in four stages on processors (two threads each), 16 windows per step, AdamW, a cosine schedule over the planned number of steps, and averaged weights (EMA 0.998). The scripts of stages 1 to 3 are kept here as they were run, with the paths of the scratch folder replaced by those of the repository; stage 4 used `train_clock.py` and `atlas_windows.py` of the parent folder. Run from `experiments/evidence_pool` with `PYTHONPATH=.`.

| Stage | Command (kind, planned steps, batch, width, layers, output, threads, start, rate, seed) | Steps run | Result |
|---|---|---|---|
| 1, seven first networks | `clock_training/train_full.py clock 6000 16 128 4 F_clock.pt 2 runs/f_plain_s1 5e-4` | 3,000 (stopped) | `F_clock.pt`, from the matched transformer of the earlier tests |
| 1 | `clock_training/train_full.py writer 6000 16 128 4 F_writer.pt 2 runs/g_joint_s1 5e-4` | 3,750 (stopped) | `F_writer.pt`, from the writer of UPT-G |
| 2, atlas (85%) and seven networks (15%) | `clock_training/train_atlas.py clock 9000 16 128 4 G_clock.pt 2 F_clock.pt 6e-4 11` | 500, then restarted | `G0_clock.pt` |
| 2 | `clock_training/train_atlas.py writer 9000 16 128 4 G_writer.pt 2 F_writer.pt 6e-4 12` | 500, then restarted | `G0_writer.pt` |
| 2 | `clock_training/train_atlas.py clock 9000 16 128 4 G_clock.pt 2 G0_clock.pt 6e-4 11` | 1,250 (stopped) | `G1_clock.pt` |
| 2 | `clock_training/train_atlas.py writer 9000 16 128 4 G_writer.pt 2 G0_writer.pt 6e-4 12` | 9,000 | **`writer.pt`** |
| 3, Gaussian process inside | `clock_training/train_krige.py krige 7000 16 128 4 K.pt 2 G1_clock.pt 6e-4 21` | 7,000 | **`K.pt`** |
| 4, reports that stand alone | `train_clock.py krige 6000 16 128 4 P1.pt 2 K.pt 4e-4 41` | 6,000 | **`P1.pt`** |
| 4 | `train_clock.py krige 9000 16 128 4 P2.pt 2 F_clock.pt 6e-4 31` | 9,000 | **`P2.pt`** |

Stage 2 was restarted after 500 steps because the sampler of the atlas was changed: before, every network of the atlas was equally likely; after, the five archives are drawn with fixed shares (Iowa Environmental Mesonet 45%, USGS 30%, AirNow 13%, NOAA 6%, SMHI 6%), as in `atlas_v1.py`. In stages 2 and 3 the calibration comes first in half of the windows. In stage 4 (`atlas_windows.py`) it comes first in 55% of the atlas windows, and in a quarter of them every report stands alone soon after the calibration, as in the third design of the fourth test.

The 32 kernels of the second Gaussian process in the pool (`SPECS32` in `bank.py`) were chosen by `pick_bank.py`: every kernel of `bank.ALL` was scored on training windows of the atlas (three seeds) for a report right after the calibration, between calibration rows and later, and 32 kernels were added greedily by the mean log score of their evidence-weighted mixture. Running its second step on the stored scores gives the same 32 kernels.

Training used only the atlas and the source periods of the seven first networks, which end before the days of the first test. None of the networks of the third or the fourth test is in the atlas or among the seven.
