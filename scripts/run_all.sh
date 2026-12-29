#!/usr/bin/env bash
# Rebuilds the layers, both model runs and the figures.
# Layout: <project>/repo = this repository, <project>/data/raw = raw downloads (list: scripts/urls.txt),
# <project>/out = results, <project>/report = figures. Run from anywhere: bash repo/scripts/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${PY:-python3} -I"
S=repo/scripts
mkdir -p out report
$PY $S/prep_layers.py "$PWD"
$PY $S/flood_fraction.py "$PWD"
$PY $S/analyze.py "$PWD" "$PWD/repo/criteria.json" "$PWD/out/v1"
$PY $S/analyze.py "$PWD" "$PWD/repo/criteria_v2.json" "$PWD/out/v2"
for s in 1 2 3; do $PY $S/analyze.py "$PWD" "$PWD/repo/criteria_v2.json" "$PWD/out/expert/seed$s" --seed $s; done
$PY $S/check_baseline.py out/v1/results.json
mkdir -p out/rerun_fixed && cp -r out/v1 out/rerun_fixed/v1
$PY $S/check_extra.py "$PWD" "$PWD/out/rerun_fixed"
$PY $S/analyze.py "$PWD" "$PWD/out/rerun_fixed/criteria_v1_plus_connectivity.json" "$PWD/out/rerun_fixed/v1_plus_conn"
for s in 1 2 3; do $PY $S/analyze.py "$PWD" "$PWD/repo/criteria.json" "$PWD/out/rerun_fixed/seed$s/v1" --seed $s; done
$PY $S/make_figures.py "$PWD"
$PY $S/report_numbers.py "$PWD"
