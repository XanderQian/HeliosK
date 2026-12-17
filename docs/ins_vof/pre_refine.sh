#!/usr/bin/env bash
# Analyse a finished tin_pre_refine_3d or tin_predictive_3d segment on PBS.
# Arguments are solver output, report directory, Silo reader, then optional
# L3 and L2 solver outputs on the same 16-micron root mesh.
set -euo pipefail
: "${PBS_JOBID:?Run this analysis on a PBS compute node}"
p=$1
dst=$2
binary=$3
root=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$dst"
cp "$p/history.csv" "$dst/"
if [[ -f "$p/laser_balance.csv" ]]; then cp "$p/laser_balance.csv" "$dst/"; fi
python "$root/rim_instability.py" "$p" "$dst" --base-dx 1.6e-5
python "$root/pinch_history.py" "$p" "$dst" --base-dx 1.6e-5 --interval 8 --plot
python "$root/sheet_topology.py" "$p" "$dst" --base-dx 1.6e-5 --interval 8 --plot
label=L4
if head -1 "$p/geometry.csv" | grep -q predicted_thickness; then
    label=Predictive
    python "$root/amr_figures.py" "$p" "$dst/forecast.png" --forecast
fi
cases=(--case "$label" "$p" 1.6e-5)
if [[ $# -ge 4 ]]; then cases+=(--case L3 "$4" 1.6e-5); fi
if [[ $# -ge 5 ]]; then cases+=(--case L2 "$5" 1.6e-5); fi
t=$(tail -1 "$p/history.csv" | cut -d, -f2)
python "$root/film_resolution.py" "$dst" "${cases[@]}" --max-time "$t"
if awk -F, 'NR>1 && $6!="nan" {ok=1} END {exit !ok}' "$dst/rim_history.csv"; then
    python "$root/rim_figures.py" "$dst" "$dst" --geometry "$p/geometry.csv"
else
    python "$root/rim_figures.py" "$dst" "$dst"
fi
python "$root/amr_figures.py" "$p" "$dst/levels.png"
python "$root/fragment_sensitivity.py" "$p" "$dst/sensitivity.csv" --binary "$binary"
python "$root/instability_figures.py" "$p" "$dst" --binary "$binary"
