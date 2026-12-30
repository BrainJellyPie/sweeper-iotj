#!/bin/bash
# Runs all experiments in the order of their dependencies.  Finished results are kept, so that an interrupted run can be continued.
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1
unset PYTHONSAFEPATH                       # the scripts import modules that lie beside them
R="${SWEEPER_RUNS:-$PWD/runs}"; export SWEEPER_RUNS="$R"; mkdir -p "$R"
ALL=LA,Bay,Bavaria,EastGermany,Telecom439,Telecom474; TWO=LA,Bavaria
P=${PYTHON:-python}

$P code/prepare_rivers.py
$P code/test_count_factor.py                                    # compiles the C part and compares it with an enumeration

# neighborhood groups
$P code/run_ours.py "$R/ours" $ALL .25 0-2
SWEEPER_FUSED=0 $P code/run_main.py "$R/main" $ALL .25 0-0 all     # these runs of the article used AdamW without fused updates,
SWEEPER_FUSED=0 $P code/run_main.py "$R/main" LA,Telecom439 .25 1-1 all       # which rounds differently and changes the scores slightly
$P code/run_main.py "$R/main" $ALL .25 1-2 all
for f in .1 .4; do $P code/run_ours.py "$R/dours" $ALL $f 0-1; $P code/run_main.py "$R/density" $ALL $f 0-1 core; done
for t in radio ablate lost history; do $P code/extra.py $t "$R/extra" $TWO 0-1; done
$P code/extra_gnn.py "$R/extra" 0/1
$P code/run_queries.py "$R/ours" "$R/queries" $ALL 0-1
$P code/case.py "$R/ours" "$R"

# one receiver with randomized groups
jobs() { for n in $2; do for s in $3; do echo -n "$1:$n:$s "; done; done; }
SIX="LA Bay Bavaria EastGermany Telecom439 Telecom474"; FOUR="LA Bay Bavaria EastGermany"; PAIR="LA Bavaria"
for t in clear clear2 ising_clear ising_weak weak weak2; do $P exp/tasks.py $(jobs $t "$SIX" "0 1"); done
$P exp/tasks.py $(jobs ising_local "$SIX" "0 1 2")
for t in short32 short16 queries_only aloha polling; do $P exp/tasks.py $(jobs $t "$SIX" 0); done
for t in common cell earlier; do $P exp/tasks.py $(jobs $t "$FOUR" 0); done
for t in impaired impaired_local ising_impaired ising_known history removal strong_error; do $P exp/tasks.py $(jobs $t "$PAIR" 0); done
$P exp/tasks.py rates:Bavaria:0 $(jobs outages "$PAIR" "0 1") $(jobs undisturbed LA "0 1") $(jobs unused EastGermany "3 4 5") $(jobs asked "LA Bay" "0 1") $(jobs asked "Bavaria EastGermany" 0)

# evaluations, tables and figures
for s in evaluate intervals times splitting sequences sequences_prior detection average print_tables figdata; do echo "== $s"; $P exp/$s.py; done
for f in fig1_overview fig2_receiver fig3_events fig4_modules fig5_conditions fig6_cost figS1_neighborhood figS2_shortrange; do $P figs/$f.py; done
