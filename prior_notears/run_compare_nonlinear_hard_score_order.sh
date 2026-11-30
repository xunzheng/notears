#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/liay/linux/miniconda3/envs/notears/bin/python}"
MAX_JOBS="${MAX_JOBS:-8}"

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

SEEDS=(0 1 2 3 4 5 6 7 8 9)
NUM_NODES=30
EDGE_FACTOR=2
GRAPH_TYPE=ER
SEM_TYPE=mim
NUM_SAMPLES=2000
PRIOR_RATE=0.25
EPSILON=0.05
W_THRESHOLD=0.3
LAMBDA1=0.01
LAMBDA2=0.01
ETA=0.001
RUN_SCINO="${RUN_SCINO:-0}"
prefix=nonlinear_hard_vs_score_topic_nogam
extra_args=(--topic-root "${TOPIC_ROOT:-${PROJECT_ROOT}/external/causalchange}")
if [[ "${RUN_SCINO}" == 1 ]]; then
    prefix+="_scino"
    extra_args+=(
        --with-scino
        --scino-root "${SCINO_ROOT:-${PROJECT_ROOT}/external/SciNO}"
        --scino-device "${SCINO_DEVICE:-cpu}"
        --scino-epochs "${SCINO_EPOCHS:-2000}"
        --scino-ordering-samples "${SCINO_ORDERING_SAMPLES:-1000}"
        --scino-eval-batch-size "${SCINO_EVAL_BATCH_SIZE:-16}"
    )
fi

cd "${PROJECT_ROOT}"
output_dir="${PROJECT_ROOT}/${prefix}_order"
mkdir -p "${output_dir}/log"

for seed in "${SEEDS[@]}"; do
    stem="${prefix}_${SEM_TYPE}_d${NUM_NODES}_rate${PRIOR_RATE}_seed${seed}"
    output="${output_dir}/${stem}.json"
    log="${output_dir}/log/${stem}.log"
    echo "Starting seed ${seed}; log: ${log}"
    (
        "${PYTHON_BIN}" -u -m prior_notears.compare_nonlinear_hard_score_order \
            --seed "${seed}" --num_nodes "${NUM_NODES}" --num_edges_per_node "${EDGE_FACTOR}" \
            --graph_type "${GRAPH_TYPE}" --sem_type "${SEM_TYPE}" --num_samples "${NUM_SAMPLES}" \
            --prior_rate "${PRIOR_RATE}" --epsilon "${EPSILON}" --w_threshold "${W_THRESHOLD}" \
            --lambda1 "${LAMBDA1}" --lambda2 "${LAMBDA2}" --eta "${ETA}" \
            --output "${output}" "${extra_args[@]}"
        if [[ ! -s "${output}" ]]; then
            echo "Expected result file was not created: ${output}" >&2
            exit 1
        fi
    ) > "${log}" 2>&1 &
    pids[$!]="${log}"
    if (( ${#pids[@]} >= MAX_JOBS )); then
        wait_for_one
    fi
done

while (( ${#pids[@]} > 0 )); do
    wait_for_one
done
if (( failed_jobs )); then
    echo "${failed_jobs} comparison job(s) failed. Check the logs." >&2
    exit 1
fi
echo "Saved comparison results to ${output_dir}"
