# SWEEPER: identifying devices in alarm from overlapping counts

Code of all experiments, tables and figures of the article and its supplementary material. Data, results and trained models are not included. All of them except the input data are written by the scripts.

## Environment

- Linux on x86-64, Python 3.13, a C compiler (`gcc`); a GPU is not required
- Python packages in the versions of `requirements.txt`:

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The C part (`code/count_factor.c`) is compiled when it is used for the first time.

## Input data

The scripts read the data from `data/` in this folder or from the folder in the environment variable `SWEEPER_DATA`. The data are public and not included. They have to be obtained from their original sources and remain subject to the terms of these sources.

| Data | Source | What is needed |
|---|---|---|
| METR-LA and PEMS-BAY, traffic speeds every 5 min and sensor positions (Li et al., ICLR 2018) | https://github.com/liyaguang/DCRNN | `metr-la.h5` and `pems-bay.h5` (download links in the README of the source), `graph_sensor_locations.csv` and `graph_sensor_locations_bay.csv` (folder `data/sensor_graph` of the source) |
| CausalRivers, discharge of the river gauges and maps (Stein et al., ICLR 2025) | https://github.com/CausalRivers/causalrivers | `product.zip` (release `First_release`) |
| Alarm logs of the PCIC 2021 Causal Discovery Competition with the link topology | https://github.com/gcastle-hub/dataset | `24V_439N_Microwave.tar.gz` and `25V_474N_Microwave.tar.gz` (folder `alarm` of the source) |

With all downloaded files in one folder `downloads/` beside this README, the following commands prepare the input:

```
mkdir -p data/traffic data/rivers data/alarm/x_24V_439N_Microwave data/alarm/x_25V_474N_Microwave
cp downloads/metr-la.h5 downloads/pems-bay.h5 downloads/graph_sensor_locations*.csv data/traffic/
unzip downloads/product.zip -d data/rivers
tar -xzf downloads/24V_439N_Microwave.tar.gz -C data/alarm/x_24V_439N_Microwave
tar -xzf downloads/25V_474N_Microwave.tar.gz -C data/alarm/x_25V_474N_Microwave
python code/prepare_rivers.py                     # hourly discharge series, needs about 2 GB of memory
```

The scripts expect these files:

```
data/traffic/   metr-la.h5, pems-bay.h5                       pandas tables, one row every 5 min, one column for each sensor
                graph_sensor_locations.csv                    index, sensor_id, latitude, longitude (with header)
                graph_sensor_locations_bay.csv                sensor_id, latitude, longitude (without header)
data/rivers/product/   rivers_ts_{bavaria,east_germany}.csv   datetime, one column for each gauge, one row every 15 min
                       rivers_meta_{bavaria,east_germany}.csv ID, X, Y and further columns
                       visualization/bavaria/                 maps for Fig. S1
data/rivers/    {bavaria,east_germany}_1h.pkl                 written by code/prepare_rivers.py
data/alarm/x_NAME/NAME/   Alarm.csv                           alarm_id, device_id, start_timestamp, end_timestamp (s)
                          Topology.npy                        adjacency matrix of the links
```

The snapshots of each network are derived at the first use and stored as `data/cache_NETWORK.npz`. This command prints the number of devices, of groups, and of training and test snapshots with at least four devices in alarm:

```
cd code && python -c "from fields import *; [print(n, f['N'], int(.25 * f['N']), len(f['tr']), len(f['te'])) for n in FIELDS for f in [field(n)]]"; cd ..
```

| Network | Devices | Groups | Training | Test |
|---|---|---|---|---|
| `LA` | 207 | 51 | 3743 | 1801 |
| `Bay` | 325 | 81 | 3778 | 2199 |
| `Bavaria` | 479 | 119 | 3581 | 2249 |
| `EastGermany` | 505 | 126 | 4921 | 3615 |
| `Telecom439` | 439 | 109 | 5184 | 2532 |
| `Telecom474` | 474 | 118 | 5173 | 2523 |

## Conditions of the evaluation

- **Alarms:** `code/fields.py`. Roads: speed below 62 % of the 85 % quantile, one snapshot every 15 min. Rivers: discharge above the 95 % quantile, one snapshot every 3 h. Both quantiles are computed from the training period. Telecommunication: five minutes after an entry in the log, one snapshot every minute.
- **Split in time:** 60 % training, 10 % validation, 30 % test, separated by a gap of one day (telecommunication: one hour). Only snapshots with at least four devices in alarm are used. From them, 400 validation and 500 test snapshots are drawn once and are the same for all decoders and repetitions (`setup` in `code/common.py`).
- **Groups:** 25 groups per 100 devices with 8 to 20 members, 10 or 40 in some studies. One receiver uses randomized groups (`rgroups` in `exp/base.py`), short-range receivers use neighborhood groups (`groups` in `code/fields.py`). Both are drawn anew for each repetition.
- **Radio:** clear signal with 10 dB and 512 symbols per slot, weak signal with 0 dB and 128 symbols, power control error of 1 dB. Test measurements are simulated symbol by symbol, training and validation measurements are drawn with the same mean and variance.
- **Repetitions:** 0 and 1 for the main comparison with one receiver (only 0 with 10 groups per 100 devices), 0 to 2 for the main comparison with neighborhood groups. `run_all.sh` contains the repetitions of the other studies.
- **Thresholds:** selected for each decoder with the F1 score of the validation snapshots. The studies of queries, slots, and time use a threshold of one half and 150 snapshots per repetition, evenly distributed in the test period.
- **Fixed settings in single studies:** the tasks `common` and `history` use the Ising prior with a penalty of 0.3 and six partners instead of the selection with validation snapshots. In the queries with neighborhood groups (`run_queries.py`), LMMSE keeps its threshold from the validation snapshots, and belief propagation uses 60 instead of 100 iterations for each estimate.
- **Aggregation:** the F1 score is computed for each snapshot and averaged over the snapshots, then over the repetitions. Means of several networks give each network the same weight. The 95 % intervals resample the repetitions and blocks of one day (roads), two weeks (rivers), or one hour (telecommunication) 4000 times (`exp/intervals.py`).

## Running the experiments

```
bash run_all.sh
```

runs everything in the order below. Finished results are kept, and an interrupted run continues where it stopped. The complete run takes about one day with a single process, and independent commands can run in parallel. Results are written to `runs/` or to the folder in the environment variable `SWEEPER_RUNS`, and figures to `figs/`.

Several tasks read the results of tasks that precede them in `run_all.sh`. For example, `aloha` and `queries_only` need `ising_clear`.

A short test with one network:

```
python code/test_count_factor.py                  # C part against the enumeration of all states
python code/run_ours.py runs/ours LA .25 0-0      # SWEEPER with neighborhood groups, about one minute
python exp/tasks.py clear:LA:0                    # one receiver, SWEEPER and two baselines, a few minutes
```

| Step | Command | Result |
|---|---|---|
| 1 | `code/prepare_rivers.py`, `code/test_count_factor.py` | hourly river data, test of the C part |
| 2 | `code/run_ours.py`, `code/run_main.py` | neighborhood groups: `runs/ours`, `runs/main` (25 groups per 100 devices), `runs/dours`, `runs/density` (10 and 40) |
| 3 | `code/extra.py`, `code/extra_gnn.py`, `code/run_queries.py`, `code/case.py` | neighborhood groups: radio conditions, removal of parts, outages, short histories (`runs/extra`), queries (`runs/queries`), example of Fig. S1 |
| 4 | `exp/tasks.py TASK:NETWORK:REPETITION ...` | one receiver with randomized groups and further conditions: `runs/one/TASK_NETWORK_REPETITION.json` |
| 5 | `exp/evaluate.py`, `intervals.py`, `times.py`, `splitting.py`, `sequences.py`, `sequences_prior.py`, `detection.py`, `average.py` | evaluations from the stored results, confidence intervals, protocols |
| 6 | `exp/print_tables.py` | values of all tables: `runs/tables.txt` |
| 7 | `exp/figdata.py`, `figs/fig*.py` | `figs/*.pdf` |

The settings that were selected with validation snapshots are fixed in `code/common.py` (`FINAL`, `LR`, defaults of `train`). All random numbers have fixed seeds. Rounding still changes the scores of the trained decoders slightly, so that another processor or other versions of the libraries lead to small differences. For the same reason, `run_all.sh` sets `SWEEPER_FUSED=0` for the runs of the article whose optimizer did not use fused updates.

## Tables and figures

`exp/print_tables.py` prints the values of the tables and of the text, except where another script prints them directly. They come from these scripts and tasks:

| Article and supplement | Script or task |
|---|---|
| Table II | `code/fields.py` |
| Tables III, S-IV to S-VII | tasks `clear`, `clear2`, `ising_clear`, `weak`, `weak2`, `ising_weak`, `short32`; `intervals.py` |
| Tables S-VIII to S-XI | `run_ours.py`, `run_main.py`, task `ising_local`; `intervals.py` |
| Table S-III | task `rates` |
| Tables S-XII, S-XIII | tasks `common`, `cell` |
| Table S-XIV | `run_ours.py` and `run_main.py` with 10 and 40 groups per 100 devices |
| Tables S-XV, S-XX, S-XXIII | `extra.py` with `radio`, `history`, `ablate`; `extra_gnn.py` |
| Tables S-XVI, S-XVII | tasks `impaired`, `ising_impaired`, `ising_known`, `impaired_local` |
| Table S-XVIII | `extra.py lost`, task `outages` |
| Tables S-XIX, S-XXI, S-XXII | tasks `history`, `earlier`, `removal` |
| Tables S-XXIV to S-XXVI | `run_queries.py`, tasks `asked`, `weak`, `queries_only` |
| Tables IV, S-XXVII, S-XXIX, S-XXX | tasks `weak`, `short32`, `short16`, `queries_only`, `polling`; `times.py` |
| Table S-XXVIII | `detection.py` (printed directly) |
| Tables S-XXXI to S-XXXV | task `aloha`; `evaluate.py`, `splitting.py`, `sequences.py`, `sequences_prior.py` |
| Second evaluation in East Germany (Section S-V) | `evaluate.py`, task `unused` |
| Average of two baselines with neighborhood groups (Section S-VI) | `average.py` (printed directly) |
| Training without impairments (Section S-VII), power control error of 3 dB (Section S-X) | tasks `undisturbed`, `strong_error` |
| Figs. 1 to 6, S1, S2 | `figdata.py`, then `figs/fig1_overview.py`, `fig2_receiver.py`, `fig3_events.py`, `fig4_modules.py`, `fig5_conditions.py`, `fig6_cost.py`, `figS1_neighborhood.py`, `figS2_shortrange.py` |

## Names in the code

| Name | Meaning |
|---|---|
| `Ours`, `PairBP` | SWEEPER with the neural prior, SWEEPER with the Ising prior |
| `GNN`, `NEBP`, `NeuralBP`, `BP`, `LDAMP`, `MLP`, `LMMSE` | bipartite GNN, neural-enhanced BP, neural BP, belief propagation, learned AMP, deep QGT, LMMSE |
| `Former`, `Logistic`, `kNN`, `BoxLS` | transformer, logistic regression, mean of the most similar past snapshots, least squares with a penalty and values between zero and one |
| `LA`, `Bay`, `Bavaria`, `EastGermany`, `Telecom439`, `Telecom474` | the six networks |
| `A`, `y`, `X`, `pi` | groups (M x N), measurements, states, alarm rates |
| `L`, `snr`, `err` | symbols per slot, SNR in dB, standard deviation of the power control error in dB |
| `clear`, `weak` | 10 dB with 512 symbols, 0 dB with 128 symbols |
| `doubt` | queries in the order of uncertainty |
| `wrong` | errors, i.e., devices of a snapshot with an incorrectly estimated state |

The typeface in `figs/` (Inter) is distributed under the license in `figs/Inter-license.txt`.
