#!/usr/bin/env bash
# Sync local sources through the configured "sugon" SSH alias and submit a
# two-phase, 2D droplet PBS job. Configure/build/run all execute inside PBS.
# Run from Kubuntu: bash scripts/run.sh
# Run on the cluster after a manual sync: bash scripts/run.sh --cluster
set -euo pipefail

usage()
{
    cat <<'HELP'
Usage:
  bash scripts/run.sh
      Sync this checkout to sugon:~/HeliosK and submit the PBS job there.
  bash scripts/run.sh --cluster
      Submit from an already-synchronized checkout on the cluster.
  bash scripts/run.sh --oscillating-drop
      Sync and submit the ALPACA oscillating-drop comparison (no laser).
  bash scripts/run.sh --cluster --oscillating-drop
      Submit that comparison from the cluster checkout.
  bash scripts/run.sh --sharp-drop
      Sync and submit the sharp-interface oscillating drop on four cores.
  bash scripts/run.sh --cluster --sharp-drop
      Submit the sharp case from the cluster checkout.

The PBS job uses queue batch, one node with four CPU cores, and a one-hour
walltime. It activates hpc, configures the 2D two_phase model, builds heliosk,
then runs examples/two_phase_laser_2d.yaml directly from the project directory.
With --oscillating-drop it runs examples/oscillating_drop_2d.yaml and computes
liquid-mass and oscillation-period diagnostics after the solver completes.
This option requests sixteen CPU cores and uses sixteen MPI processes,
with one OpenMP thread per process, and a four-hour walltime limit.
With --sharp-drop it builds sharp_interface in build/sharp2d and uses four
MPI processes with an eight-hour walltime limit. AMR is read from
examples/oscillating_drop_sharp_2d.yaml (disabled in the default example).
Its log is Log/heliosk_sharp_drop_noamr_4core.log and its results are in
output/oscillating_drop_sharp_2d_noamr_4core/. Enabling AMR with max_level > 0
in that YAML selects the amr_4core suffix instead. PBS output is discarded;
each job writes its build and solver output directly to its Log/ file.

The build uses build/two_phase2d. PBS is written to laser_2d.pbs, the log to
Log/heliosk_laser.log, and results to the YAML-configured output directory.
The oscillating-drop option uses oscillating_drop_2d.pbs,
Log/heliosk_oscillating_drop.log, and output/oscillating_drop_2d/.
HELP
}

mode=local
simulation=laser
for argument in "$@"; do
    case "$argument" in
        --help|-h)
            usage
            exit 0
            ;;
        --cluster)
            mode=--cluster
            ;;
        --oscillating-drop)
            simulation=oscillating_drop
            ;;
        --sharp-drop)
            simulation=sharp_drop
            ;;
        *)
            usage >&2
            exit 2
            ;;
    esac
done

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_dir"

if [[ "$mode" != --cluster ]]; then
    command -v rsync >/dev/null
    command -v ssh >/dev/null
    printf '%s\n' 'Syncing sources to sugon:~/HeliosK/ ...'
    # Explicit source paths preserve remote dependencies, builds, outputs,
    # scheduler files, AGENTS.md and machine-specific configuration.
    rsync -az --relative --exclude='.git/' \
        src test examples scripts tools extern_libs/src/Cabana \
        CMakeLists.txt CMakePresets.json .clang-format \
        sugon:~/HeliosK/
    if [[ "$simulation" == oscillating_drop ]]; then
        exec ssh sugon 'bash "$HOME/HeliosK/scripts/run.sh" --cluster --oscillating-drop'
    fi
    if [[ "$simulation" == sharp_drop ]]; then
        exec ssh sugon 'bash "$HOME/HeliosK/scripts/run.sh" --cluster --sharp-drop'
    fi
    exec ssh sugon 'bash "$HOME/HeliosK/scripts/run.sh" --cluster'
fi

command -v qsub >/dev/null || {
    printf '%s\n' 'qsub is unavailable. Run --cluster on the PBS login node.' >&2
    exit 1
}
mkdir -p "$repo_dir/Log"
if [[ "$simulation" == sharp_drop ]]; then
    # Match the output suffix to the effective AMR switch in the source YAML.
    # Physics and output timing continue to be configured in that one file.
    run_suffix=$(awk '
        /^amr:/ { in_amr=1; next }
        in_amr && /^[^[:space:]#]/ { in_amr=0 }
        in_amr && $1 == "enable:" { enabled=tolower($2) }
        in_amr && $1 == "max_level:" { level=$2+0 }
        END {
            active=(enabled=="true" || enabled=="yes" || enabled=="on" || enabled=="1") && level>0
            print active ? "amr_4core" : "noamr_4core"
        }
    ' examples/oscillating_drop_sharp_2d.yaml)
    sed -e 's/^#PBS -N heliosk_drop8$/#PBS -N heliosk_sharp4/' \
        -e 's/^#PBS -l nodes=1:ppn=8$/#PBS -l nodes=1:ppn=4/' \
        -e 's/^#PBS -l walltime=04:00:00$/#PBS -l walltime=08:00:00/' \
        -e 's/HELIOSK_CORES:-8/HELIOSK_CORES:-4/' \
        -e "s/HELIOSK_RUN_SUFFIX:-}/HELIOSK_RUN_SUFFIX:-$run_suffix}/" \
        -e 's/HELIOSK_CASE:-oscillating_drop/HELIOSK_CASE:-sharp_drop/' \
        scripts/oscillating_drop_8core.pbs > sharp_drop_2d.pbs
    job_id=$(qsub -N heliosk_sharp4 -v HELIOSK_CASE=sharp_drop \
        -o /dev/null -e /dev/null sharp_drop_2d.pbs)
    printf 'Submitted sharp-interface PBS job: %s\n' "$job_id"
    printf 'Log: %s/Log/heliosk_sharp_drop_%s.log\n' "$repo_dir" "$run_suffix"
    printf 'Results: %s/output/oscillating_drop_sharp_2d_%s/phase.visit\n' "$repo_dir" "$run_suffix"
    printf 'Check status: qstat %s\n' "$job_id"
    exit 0
fi
input_file="$repo_dir/examples/two_phase_laser_2d.yaml"
pbs_stem=laser_2d
log_stem=heliosk_laser
job_name=heliosk2d
result_dir=tin_laser_2d
cpu_cores=4
wall_time=01:00:00
if [[ "$simulation" == oscillating_drop ]]; then
    input_file="$repo_dir/examples/oscillating_drop_2d.yaml"
    pbs_stem=oscillating_drop_2d
    log_stem=heliosk_oscillating_drop
    job_name=heliosk_drop
    result_dir=oscillating_drop_2d
    cpu_cores=16
    wall_time=04:00:00
fi
[[ -f "$input_file" ]] || {
    printf 'Input file not found: %s\n' "$input_file" >&2
    exit 1
}

cat > "$repo_dir/$pbs_stem.pbs" <<'PBS'
#!/usr/bin/env bash
#PBS -N heliosk2d
#PBS -q batch
#PBS -l nodes=1:ppn=4
#PBS -l walltime=01:00:00
#PBS -j oe
#PBS -o /dev/null
#PBS -e /dev/null

set -eo pipefail
repo_dir=${PBS_O_WORKDIR:?Submit this PBS file from the HeliosK project directory}
# Write directly to the shared project log instead of waiting for PBS to
# deliver its compute-node stdout spool. Discard the redundant PBS output.
simulation=${HELIOSK_CASE:-laser}
log_stem=heliosk_laser
input_file=examples/two_phase_laser_2d.yaml
cpu_cores=4
if [[ "$simulation" == oscillating_drop ]]; then
    log_stem=heliosk_oscillating_drop
    input_file=examples/oscillating_drop_2d.yaml
    cpu_cores=16
fi
mkdir -p "$repo_dir/Log"
exec > "$repo_dir/Log/$log_stem.log" 2>&1

# Conda activation scripts may reference unset variables; enable nounset after
# activation. Prefer the current cluster installation, retaining the older path.
if [[ -f "$HOME/miniforge3/etc/profile.d/conda.sh" &&
      -d "$HOME/miniforge3/envs/hpc" ]]; then
    source "$HOME/miniforge3/etc/profile.d/conda.sh"
    conda activate "$HOME/miniforge3/envs/hpc"
elif [[ -f "$HOME/micromamba/envs/hpc/etc/profile.d/conda.sh" ]]; then
    source "$HOME/micromamba/envs/hpc/etc/profile.d/conda.sh"
    conda activate "$HOME/micromamba/envs/hpc"
else
    printf '%s\n' 'Cannot locate the cluster hpc conda environment.' >&2
    exit 1
fi
set -u

printf 'PBS job: %s\n' "${PBS_JOBID:-unknown}"
printf 'Node: %s\n' "$(hostname)"
printf 'Conda environment: %s\n' "$CONDA_PREFIX"
printf 'Input: %s/%s\n' "$repo_dir" "$input_file"
if [[ "$simulation" == oscillating_drop ]]; then
    printf 'Parallelism: %s MPI processes, 1 OpenMP thread per process\n' "$cpu_cores"
else
    printf 'Parallelism: 1 MPI process, %s OpenMP threads\n' "$cpu_cores"
fi

cd "$repo_dir"
cmake -S . -B build/two_phase2d -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DHELIOSK_DIM=2 \
    -DHELIOSK_MODEL=two_phase
cmake --build build/two_phase2d --target heliosk --parallel "$cpu_cores"

export OMP_PLACES=threads

if [[ "$simulation" == oscillating_drop ]]; then
    export OMP_NUM_THREADS=1
    export OMP_PROC_BIND=false
    mpiexec --hostfile "${PBS_NODEFILE:?PBS node file is required}" \
        --map-by slot --bind-to core -n "$cpu_cores" \
        ./build/two_phase2d/heliosk "$input_file"
    cmake --build build/two_phase2d --target analyze_oscillating_drop --parallel "$cpu_cores"
    ./build/two_phase2d/analyze_oscillating_drop \
        output/oscillating_drop_2d/phase.visit \
        output/oscillating_drop_2d/diagnostics.csv
else
    export OMP_NUM_THREADS="$cpu_cores"
    export OMP_PROC_BIND=spread
    ./build/two_phase2d/heliosk "$input_file"
fi
PBS

# Keep the generated PBS file usable when it is submitted directly later.
sed -i -e "s/^#PBS -N heliosk2d$/#PBS -N $job_name/" \
    -e "s/^#PBS -l nodes=1:ppn=4$/#PBS -l nodes=1:ppn=$cpu_cores/" \
    -e "s/^#PBS -l walltime=01:00:00$/#PBS -l walltime=$wall_time/" \
    -e "s/HELIOSK_CASE:-laser/HELIOSK_CASE:-$simulation/" \
    "$repo_dir/$pbs_stem.pbs"

# PBS may append when delivering output to an existing file. Start this
# submission with an empty log so previous runs do not appear in its output.
: > "$repo_dir/Log/$log_stem.log"
job_id=$(qsub -N "$job_name" -v "HELIOSK_CASE=$simulation" \
    -o /dev/null -e /dev/null "$repo_dir/$pbs_stem.pbs")
printf '\nSubmitted PBS job: %s\n' "$job_id"
printf 'Build/run log: %s/Log/%s.log\n' "$repo_dir" "$log_stem"
printf 'Results: %s/output/%s/phase.visit\n' "$repo_dir" "$result_dir"
printf 'Check status on the cluster: qstat %s\n' "$job_id"
