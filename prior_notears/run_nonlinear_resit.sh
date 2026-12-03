#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/liay/linux/miniconda3/envs/notears/bin/python}"
MAX_JOBS="${MAX_JOBS:-4}"

if [[ ! "${MAX_JOBS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "MAX_JOBS must be a positive integer." >&2
    exit 1
fi

if (( BASH_VERSINFO[0] < 5 || (BASH_VERSINFO[0] == 5 && BASH_VERSINFO[1] < 1) )); then
    echo "Rolling scheduling requires Bash 5.1 or newer." >&2
    exit 1
fi

# Limit numerical-library threads in each concurrent process.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

declare -A pids=()
failed_jobs=0
wait_for_one() {
    local finished_pid status=0
    wait -n -p finished_pid "${!pids[@]}" || status=$?

    # Already-finished children may no longer be eligible for wait -n.
    # Explicit wait still retrieves their saved exit status.
    if [[ -z "${finished_pid:-}" ]]; then
        for finished_pid in "${!pids[@]}"; do
            break
        done
        status=0
        wait "${finished_pid}" || status=$?
    fi

    if (( status != 0 )); then
        failed_jobs=$((failed_jobs + 1))
        echo "Experiment failed (exit ${status}); log: ${pids[$finished_pid]}" >&2
    fi
    unset 'pids[$finished_pid]'
    return 0
}

SEEDS=({0..9})
# NODE_COUNTS=(20 30 50)
NODE_COUNTS=(10 40)
GRAPH_SETTINGS=(
    # "ER:1"
    "ER:2"
    # "ER:4"
    # "SF:4"
)
SEM_TYPES=(
    # mlp
    # mim
    gp
    # gp-add
)
# Sample sizes matched to the soft / hard runs (outermost loop).
NUM_SAMPLES_VALUES=(1000)
PRIOR_TYPES=(
    exist_path_pairs
)
PRIOR_RATES=(0.5)
# RESIT settings (lingam tutorial: RandomForestRegressor(max_depth=4), alpha=0.01).
ALPHA=0.01
MAX_DEPTH=4
N_ESTIMATORS=100
cd "${PROJECT_ROOT}"

run_experiment() {
    local output_dir="${PROJECT_ROOT}/nonlinear_resit_${prior_type}"
    local stem="nonlinear_resit_${prior_type}_${graph_type}${edge_factor}_d${d}_${sem_type}_n${num_samples}"
    stem+="_rate${prior_rate}_seed${seed}_alpha${ALPHA}_rf_depth${MAX_DEPTH}"
    local log_dir="${output_dir}/log"
    local result_file="${output_dir}/${stem}.json"
    local log_file="${log_dir}/${stem}.log"
    mkdir -p "${log_dir}"
    echo "Running nonlinear_resit seed=${seed} d=${d} graph=${graph_type}${edge_factor} sem=${sem_type} prior=${prior_type} rate=${prior_rate} n=${num_samples}"
    (
        "${PYTHON_BIN}" -u -m prior_notears.nonlinear_resit \
            --seed "${seed}" \
            --num_nodes "${d}" \
            --num_edges_per_node "${edge_factor}" \
            --graph_type "${graph_type}" \
            --sem_type "${sem_type}" \
            --num_samples "${num_samples}" \
            --prior_type "${prior_type}" \
            --prior_rate "${prior_rate}" \
            --alpha "${ALPHA}" \
            --max_depth "${MAX_DEPTH}" \
            --n_estimators "${N_ESTIMATORS}" \
            --output "${result_file}"
        if [[ ! -s "${result_file}" ]]; then
            echo "Expected result file was not created: ${result_file}" >&2
            exit 1
        fi
    ) > "${log_file}" 2>&1 &
    pids[$!]="${log_file}"
    if (( ${#pids[@]} >= MAX_JOBS )); then
        wait_for_one
    fi
}

for num_samples in "${NUM_SAMPLES_VALUES[@]}"; do
    for seed in "${SEEDS[@]}"; do
        for d in "${NODE_COUNTS[@]}"; do
            for graph_setting in "${GRAPH_SETTINGS[@]}"; do
                graph_type="${graph_setting%%:*}"
                edge_factor="${graph_setting##*:}"
                for sem_type in "${SEM_TYPES[@]}"; do
                    for prior_type in "${PRIOR_TYPES[@]}"; do
                        for prior_rate in "${PRIOR_RATES[@]}"; do
                            run_experiment
                        done
                    done
                done
            done
        done
    done
done

while (( ${#pids[@]} > 0 )); do
    wait_for_one
done
if (( failed_jobs )); then
    echo "nonlinear_resit: ${failed_jobs} experiment(s) failed. Check the logs." >&2
    exit 1
fi
echo "All nonlinear_resit experiments completed."
