#!/usr/bin/env bash
# Compare an uninterrupted laser run with two continuations on one PBS node.
# Invoke in an empty run directory with the path to the ins_vof executable.
set -euo pipefail
: "${PBS_JOBID:?Run on a PBS compute node}"
np=$(wc -l < "$PBS_NODEFILE")
(( np >= 2 && np <= 32 ))
root=$(cd "$(dirname "$0")" && pwd)
cp "$1" solver
sed -e '/^time:/a\  segment_steps: 16' \
    -e 's/directory: tin_predictive/directory: reference/' \
    -e 's/checkpoint_interval: .*/checkpoint_interval: 2/' \
    -e 's/checkpoint_keep: .*/checkpoint_keep: 4/' \
    -e 's/plot_interval: .*/plot_interval: 0/' \
    -e 's/geometry_interval: .*/geometry_interval: 2/' \
    -e 's/fragment_interval: .*/fragment_interval: 2/' \
    "$root/../../examples/tin_predictive_3d.yaml" > reference.yaml
mpiexec -np "$np" ./solver reference.yaml > reference.log 2>&1
test -s reference/laser_balance.csv
test ! -f reference/chk00000008.hkv
for branch in same repartition; do
    ranks=$np
    if [[ $branch == repartition ]]; then ranks=$((np/2)); fi
    sed -e 's/segment_steps: 16/segment_steps: 6/' \
        -e "s/directory: reference/directory: $branch/" \
        -e '$a restart: reference/chk00000010.hkv' reference.yaml > "$branch.yaml"
    mpiexec -np "$ranks" ./solver "$branch.yaml" > "$branch.log" 2>&1
    test ! -e "$branch/laser_balance.csv"
    test -s "$branch/chk00000016.hkv"
done
cmp reference/chk00000016.hkv same/chk00000016.hkv
for field in history geometry fragments; do
    awk -F, 'NR == 1 || $1 >= 10' "reference/$field.csv" | cmp - "same/$field.csv"
done
python "$root/sheet_topology.py" reference topology --base-dx 1.6e-5 --interval 2 --resume same --plot
python "$root/sheet_topology.py" reference unbroken --base-dx 1.6e-5 --interval 2
for field in topology_history topology_events holes bridges; do
    cmp "topology/$field.csv" "unbroken/$field.csv"
done
python - "$np" <<'PY'
import csv
from pathlib import Path
import sys

import numpy as np

def read(folder, stem):
    return np.genfromtxt(Path(folder)/(stem+'.csv'), delimiter=',', names=True, ndmin=1)

reference = read('reference', 'history')
assert np.array_equal(reference['step'], np.arange(17))
assert reference['blocks'][10] != reference['blocks'][-1]
with open('restart_comparison.csv', 'w') as stream:
    report = csv.writer(stream, lineterminator='\n')
    report.writerow(['branch', 'ranks', 'first', 'last', 'time', 'blocks', 'max_abs_dV_V',
                     'max_dt_div', 'rel_energy_difference', 'rel_time_difference',
                     'peak_level', 'thinning_sections'])
    for folder, factor in [('reference', 1), ('same', 1), ('repartition', 2)]:
        h, s = read(folder, 'history'), read(folder, 'geometry')
        expected = reference[-len(h):]
        assert np.array_equal(h['step'], expected['step'])
        assert np.array_equal(h['blocks'], expected['blocks'])
        assert h['c_min'].min() >= 0 and h['c_max'].max() <= 1
        drift = abs(h['relative_volume_error']).max()
        residual = (h['dt']*h['max_abs_div']).max()
        energy = abs(h['kinetic_energy']/expected['kinetic_energy']-1).max()
        clock = abs(h['time']-expected['time']).max()/expected['time'][-1]
        assert drift < 1.e-9 and residual < 1.1e-10
        assert max(energy, clock) < 1.e-6
        assert np.all((s['predicted_thickness'] >= 0) &
                      (s['predicted_thickness'] <= s['thickness']))
        thinner = np.count_nonzero(s['predicted_thickness'] < s['thickness'])
        assert thinner > 0
        report.writerow([folder, int(sys.argv[1])//factor, int(h['step'][0]), int(h['step'][-1]),
                         h['time'][-1], int(h['blocks'][-1]), drift, residual, energy, clock,
                         int(s['level'].max()), thinner])
print(Path('restart_comparison.csv').read_text())
PY
