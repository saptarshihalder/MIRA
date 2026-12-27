#!/bin/bash
# Everything after the design was fixed, in order: the six final networks, the single scoring of the test windows, the further
# trainings, the ablations. A finished step is not repeated, so the script can be started again after an interruption.
#     DEVICE=cuda PYTHON=python bash steps.sh          (DEVICE=cpu: without a graphics card)
set -e; cd "$(dirname "$0")"; export PYTHONPATH=$PWD; P=${PYTHON:-python}; D=${DEVICE:-cuda}; mkdir -p runs results
J=runs/f_joint_s1,runs/f_joint_s2,runs/f_joint_s3
train() { if [ $D = cuda ]; then $P colab/remote_final.py --workers ${WORKERS:-6} --only $1; else $P cpu_final.py --only $1; fi; }
once() { local n=$1; shift; [ -f runs/$n.ok ] && return; echo "$(date -u +%H:%M:%S) $n"; "$@" > runs/$n.log 2>&1 && ! grep -q Traceback runs/$n.log && date > runs/$n.ok || { echo "$n FAILED"; tail -5 runs/$n.log; exit 1; }; }
have() { for r in "$@"; do [ -f runs/$r/model.pt ] || { echo "$r is missing, stopped"; exit 1; }; done; }
once selftest $P selftest.py                                                  # exact computations against a second way, without trained networks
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
date > runs/after.done
# the final design and the second test (PROTOCOL.md, 25 December 2026, 19:07). The publishers revise recent values, so a new download differs
# from the stored one: the scores of the paper belong to data_snapshots/second.
once final_design train g_,h_
have g_joint_s{1,2,3} h_{joint,plain}
[ -f ../../data_snapshots/second/dwd_t2m_f.npz ] || once fetch_second $P fetch_second.py --out ../../data_snapshots/second
once second_windows $P second.py --out second_panels
once second_describe $P describe_second.py --panels second_panels --out results/second/windows.json
once second_score $P score_second.py --panels second_panels --out results/second --device $D --only s1,s2,s3,never,first,gauss
once second_score_all $P score_second.py --panels second_panels --out results/second --device $D --only all --third
once second_analysis $P analyze_second.py --scores results/second --out results/second/analysis.json
once second_timing $P timing_second.py --panel second_panels/second_usgs_q_f.pt --out results/second/timing_$D.json --device $D
once check_combined $P theory/check_combined.py
for s in 0 1 2; do once imagined_$s $P theory/imagined.py --seed $s --device $D --out results/theory/imagined_$s.jsonl; done
cat results/theory/imagined_[0-2].jsonl > results/theory/imagined.jsonl
once second_check $P check_second.py --scores results/second --panels second_panels --out results/second/check.json
mkdir -p results/second/parts                                                 # the CRPS with all components, one window of every group
for n in usgs_ny usgs_wa usgs_q dwd_p dwd_t2m aurn_pm25 aurn_no2; do once exact_$n $P exact_second.py --nets ${n}_f --out results/second/parts/exact_${n}.json; done
once second_exact $P exact_second.py --summary results/second/parts --out results/second/exact.json
mkdir -p results/second/parts_all                                             # the same for the averages of three networks
for n in usgs_ny usgs_wa usgs_q dwd_p dwd_t2m aurn_pm25 aurn_no2; do once exact_all_$n $P exact_second.py --nets ${n}_f --networks all --queries 2 --out results/second/parts_all/exact_${n}.json; done
once second_exact_all $P exact_second.py --summary results/second/parts_all --out results/second/exact_all.json
# added after the design was fixed, on development windows: one reader with several writers, and imagined readings for other predictors
once development train n_
have n_{any,one,none,reader} a_full a_plain
N=usgs_ny,usgs_wa,dwd_p,aurn_pm25
once variants_networks $P score_second.py --panels dev_panels --prefix dev_ --nets $N --every 8 --out results/variants --device $D --networks '{"s1": [["runs/n_any"], ["runs/a_plain"]], "old": [["runs/a_full"], ["runs/a_plain"]], "none": [["runs/n_none"], ["runs/n_reader"]]}'
once variants_gaussian $P score_second.py --panels dev_panels --prefix dev_ --nets $N --every 8 --out results/variants/gaussian --device $D --networks '{"normal": [["closed"], ["runs/a_plain"]]}'
once variants_rows $P score_second.py --panels dev_panels --prefix dev_ --nets $N --every 8 --samples 64 --top 640 --chunk 4 --pairs 32 --out results/variants/rows64 --device $D --networks '{"s1": [["runs/n_any"], ["runs/a_plain"]]}'
once larger_training train b_                                                                                # one matched transformer with twice as many blocks
have b_plain
once variants_larger $P score_second.py --panels dev_panels --prefix dev_ --nets $N --every 8 --out results/variants/larger --device $D --networks '{"b1": [["runs/n_any"], ["runs/b_plain"]]}'
once variants $P variants.py --folder results/variants --out results/variants.json
for n in ${N//,/ }; do once fill_in_$n $P fill_in.py --panels dev_panels --nets $n --every 8 --out results/variants/fill_in/$n.npz; done
once fill_in $P fill_in.py --summary results/variants/fill_in --out results/variants/fill_in.json
once outage_panels $P outages.py --panels dev_panels --out outage_panels                                    # failures in groups
for k in best block; do once outages_$k $P score_second.py --panels outage_panels/$k --prefix dev_ --nets $N --every 8 --out results/outages/$k --device $D --networks '{"s1": [["runs/n_any"], ["runs/a_plain"]], "none": [["runs/n_none"], ["runs/n_reader"]]}'; done
once outages $P outages.py --summary results/outages --random results/variants --out results/outages.json
once later_panels $P later.py --panels dev_panels --out later_panels                                          # queries after the calibration
once later_scores $P score_second.py --panels later_panels --prefix dev_ --nets $N --every 8 --out results/later --device $D --networks '{"s1": [["runs/n_any"], ["runs/a_plain"]], "none": [["runs/n_none"], ["runs/n_reader"]]}'
once later_training train l_                                                                                 # further training on windows in the order of time
have l_joint l_plain
once later_trained $P score_second.py --panels later_panels --prefix dev_ --nets $N --every 8 --out results/later_trained --device $D --networks '{"l1": [["runs/l_joint"], ["runs/l_plain"]]}'
once later $P later.py --panels dev_panels --later later_panels --summary results/later --random results/variants --trained results/later_trained --out results/later.json
for n in ${N//,/ }; do once readers_$n $P readers.py --net $n --folder dev_panels --every 8 --kinds linear,forest,process --out results/readers/simple_${n}_0.npz; done
if $P -c 'import tabicl' 2>/dev/null; then                                    # TabICLv2, package tabicl 2.2.1
  for n in ${N//,/ }; do once tabicl_$n $P readers.py --net $n --folder dev_panels --every 24 --queries 6 --kinds tabicl,upt --device $D --out results/readers/tabicl_${n}_0.npz; done
  for n in usgs_ny usgs_wa usgs_q dwd_p dwd_t2m aurn_pm25 aurn_no2; do once tabicl_second_$n $P tabicl_second.py --nets ${n}_f --device $D --out results/second/tabicl_${n}_f_0.npz; done
  once tabicl_second $P tabicl_second.py --summary results/second --out results/second/tabicl.json
fi
once readers $P readers.py --summary results/readers --out results/readers.json
# TabPFN-3.5 needs a licence key and a graphics card: modal_tabpfn.py, then tabpfn_second.py --join <folder of the parts> --out results/second and analyze_second.py once more
# the third test (PROTOCOL.md, 26 December 2026, 10:28): silent failures, certified intervals, twelve new networks, a laboratory. Everything but the further training runs on processors.
once silent_training train q_                                                                                 # the rivals: the matched transformers, trained further on silent faults
have g_joint_s1 f_plain_s1 f_plain_s2 q_plain_s1 q_plain_s2
four() { local n=$1 i; shift; for i in 0 1 2 3; do OMP_NUM_THREADS=1 once ${n}_$i "$@" --part $i/4 & done; wait; for i in 0 1 2 3; do [ -f runs/${n}_$i.ok ] || { echo "$n is not complete, stopped"; exit 1; }; done; }
for s in 0 1 2; do once silent_theory_$s $P theory/silent.py --seed $s --out results/theory/silent_$s.jsonl; done
cat results/theory/silent_[0-2].jsonl > results/theory/silent.jsonl
once third_dev_windows $P dev_third.py --panels dev_panels --out dev_third_panels                               # the same programs on development windows
once third_dev_score $P score_third.py --panels dev_third_panels --nets $N --out results/third_dev --part 7/46
once third_dev_certificate $P certify.py --panels dev_third_panels/certificate --nets $N --out results/third_dev/certificate --part 3/24
once third_dev_analysis $P analyze_third.py --scores results/third_dev --out results/third_dev/analysis.json
once third_dev_certificate_analysis $P analyze_third.py --certificate results/third_dev/certificate --out results/third_dev/certificate/analysis.json
for k in choice test; do [ -f ../../data_snapshots/third/us_wave_$k.npz ] || once fetch_third_$k $P fetch_third.py --part $k --out ../../data_snapshots/third; done
once third_windows $P third.py --part test --out third_panels
T=ca_flow,gb_level,de_level,us_tide,gb_wind,at_humid,us_speed,in_pm25,us_ozone,se_wind,us_dew,us_wave
four third_score $P score_third.py --panels third_panels --out results/third
once third_analysis $P analyze_third.py --scores results/third --out results/third/analysis.json
four third_certificate $P certify.py --panels third_panels --nets $T --out results/third_certificate --every 2
once third_certificate_analysis $P analyze_third.py --certificate results/third_certificate --out results/third_certificate/analysis.json
once third_example $P example_certificate.py --panels third_panels --folder results/third_certificate         # the report of Figure 6, chosen by a rule
once third_check $P check_third.py --scores results/third --certificate results/third_certificate --out results/third/check.json
once third_later_windows $P later_third.py --panels third_panels --out later_third_panels                        # the calibration first, all reports later
four third_later_score $P score_third.py --panels later_third_panels --out results/third_later
once third_later_analysis $P analyze_third.py --scores results/third_later --out results/third_later/analysis.json
four third_later_certificate $P certify.py --panels later_third_panels --nets $T --out results/third_later_certificate
once third_later_certificate_analysis $P analyze_third.py --certificate results/third_later_certificate --out results/third_later_certificate/analysis.json
once third_later_compare $P later_third.py --panels third_panels --later later_third_panels --out results/third_later/compare.json
four third_unseen $P unseen.py --panels third_panels --out results/third_unseen --every 2                         # silent faults of kinds that no network has seen
once third_unseen_analysis $P unseen.py --out results/third_unseen --summary results/third_unseen/analysis.json
if $P -c 'import tabicl' 2>/dev/null; then                                    # TabICLv2 on every eighth window, package tabicl 2.2.1 (added after the primary results)
  four third_tabicl $P tabicl_third.py --panels third_panels --out results/third_tabicl
  once third_tabicl_analysis $P tabicl_third.py --out results/third_tabicl --summary results/third_tabicl/analysis.json
fi
four third_diagnosis $P diagnose.py --panels third_panels --nets $T --out results/third_diagnosis --every 2       # false sensors are named, with a guaranteed rate of wrong names
once third_diagnosis_analysis $P diagnose.py --out results/third_diagnosis --summary results/third_diagnosis/analysis.json
four third_memory $P memory.py --panels third_panels --out results/third_memory --every 4                         # remembered readings as further sensors
once third_memory_analysis $P memory.py --out results/third_memory --summary results/third_memory/analysis.json
four third_later_memory $P memory.py --panels later_third_panels --out results/third_later_memory --every 1
once third_later_memory_analysis $P memory.py --out results/third_later_memory --summary results/third_later_memory/analysis.json
four settings $P settings.py --panels dev_third_panels --out results/settings
once settings_summary $P settings.py --out results/settings --summary results/settings.json
four stress $P stress.py --panels dev_third_panels --out results/stress                                           # fewer calibration rows, and failures during the calibration (development windows)
once stress_summary $P stress.py --out results/stress --summary results/stress.json
once failing_training train w_                                                                                # the rivals of stream.py: the matched transformers, trained further on failures that may begin during the calibration
have w_plain_s1 w_plain_s2
for i in 0 1 2; do OMP_NUM_THREADS=1 once stream_dev_$i $P stream_third.py --panels dev_third_panels --out results/stream_dev --windows 24 --part $i/3 & done; wait       # the silent mode over the whole window, on the windows of stress.py
once stream_dev_summary $P stream_third.py --out results/stream_dev --summary results/stream_dev/analysis.json
once stream_theory $P theory/stream.py --out results/theory/stream.json
once necessity $P theory/necessity.py --out results/theory/necessity.json
once prices $P theory/prices.py --out results/theory/prices.json                                            # exact example: price of ignoring false readings, price of not being told
once double $P theory/double.py --out results/theory/double.json                                            # k silent failures cost as much as 2k announced ones
once stream_theory_windows $P theory/stream.py --windows 6 --out results/theory/stream_windows.json
four third_stream $P stream_third.py --panels third_panels --out results/third_stream --every 2                   # sensors that fail while the calibration is still running
once third_stream_analysis $P stream_third.py --out results/third_stream --summary results/third_stream/analysis.json
for n in ${N//,/ }; do OMP_NUM_THREADS=1 once failing_dev_$n $P certify_failing.py --panels dev_third_panels/certificate --nets $n --windows 6 --out results/failing_dev & done; wait
once failing_dev_summary $P certify_failing.py --out results/failing_dev --summary results/failing_dev/analysis.json
four third_failing $P certify_failing.py --panels third_panels --out results/third_failing --every 4             # certified intervals although a sensor fails during the calibration
once third_failing_analysis $P certify_failing.py --out results/third_failing --summary results/third_failing/analysis.json
four lab $P lab.py --data ../../data_snapshots/lab/readings.npz --out results/lab
once lab_summary $P lab.py --summary results/lab --out results/lab.json
once lab_check $P check_lab.py --scores results/lab --out results/lab_check.json
four lab_stream $P lab_stream.py --out results/lab_stream                                                        # the laboratory, calibrated anew every day while its batteries run down
once lab_stream_summary $P lab_stream.py --summary results/lab_stream --out results/lab_stream.json
once groups_theory $P theory/groups.py --panels dev_third_panels --out results/theory/groups.json                 # the chain of the hidden states against the sum over all histories
once later_failing_training train x_                                                                            # the opponent in operation: trained on failures with the calibration first
once later_final_training train p_                                                                              # the two networks of UPT, trained on windows with the calibration first, never on a failure
have x_plain_s1 x_plain_s2 p_joint_s1 p_plain_s1
once average_u_joint $P average.py runs/g_joint_s1 runs/p_joint_s1 runs/u_joint                                   # 30% of the weights before and 70% of those after the last training
once average_u_plain $P average.py runs/f_plain_s1 runs/p_plain_s1 runs/u_plain
for s in 1 2; do once average_y_plain_s$s $P average.py runs/w_plain_s$s runs/x_plain_s$s runs/y_plain_s$s; done
four third_groups $P groups_third.py --panels third_panels --out results/third_groups                            # calibration first, changing conditions, failures at any time
once third_groups_analysis $P groups_third.py --out results/third_groups --summary results/third_groups/analysis.json
if [ -f data.txt.gz ]; then once humidity $P lab.py --table data.txt.gz --quantity humidity --data ../../data_snapshots/lab/humidity.npz; fi
four lab_groups $P groups_third.py --lab ../../data_snapshots/lab/humidity.npz --out results/lab_groups           # the same with the relative humidity of the laboratory
once lab_groups_summary $P groups_third.py --lab x --out results/lab_groups --summary results/lab_groups.json
# TabPFN-3.5 on the twelve networks: modal_tabpfn.py with "tabpfn_third.py --out results/third_tabpfn --part i/12", i = 0 to 11, then
once third_tabpfn_analysis $P tabpfn_third.py --out results/third_tabpfn --summary results/third_tabpfn/analysis.json
once third_tabpfn_silent_analysis $P tabpfn_third.py --silent --out results/third_tabpfn_silent --summary results/third_tabpfn_silent/analysis.json      # the same with --silent --part i/12: more reports with silent faults
four third_lattice $P lattice.py --panels third_panels --out results/third_lattice                              # intersections of the certified intervals, on windows that part D did not use
once third_lattice_analysis $P lattice.py --out results/third_lattice --summary results/third_lattice/analysis.json
once added_check $P check_added.py --out results/added_check.json                                                # TabPFN-3.5 and the intersections a second time
once operation_check $P check_operation.py --out results/operation_check.json                                       # items 6 to 9 computed a second time from the single scores
once lab_diagnosis $P diagnose.py --lab ../../data_snapshots/lab/readings.npz --out results/lab_diagnosis.npz --summary results/lab_diagnosis.json
once timing_third $P timing_third.py --panels dev_third_panels --out results/timing_third.json
[ -f ../../data_snapshots/snow/depth.npz ] || once snow_fetch $P snow.py --fetch ../../data_snapshots/snow             # ten winters of the snow stations, as sent and after the review of the experts
four snow $P snow.py --out results/snow                                                                           # real silent failures in the winters 2023/24 to 2025/26
once snow_analysis $P snow.py --summary results/snow --out results/snow/analysis.json
once snow_check $P check_snow.py --out results/snow/check.json
echo "all steps finished"
