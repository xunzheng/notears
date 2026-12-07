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

# Default to the matched comparison at d=30.
# SEEDS=({0..9})
SEEDS=({0..9})
# NODE_COUNTS=(10 20 30 40 50)
# d10 n1000 lambda2=0.01 is already done (seeds 0-9); add 10 back to rerun it.
# masked = paper Soft baseline. Done: expm d10/d40 (trials/), gate d10/d40 (ablation).
NODE_COUNTS=(10 20 30 40 50)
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
# Sample sizes (n2000 at d10 is solved even without priors; smaller n is where
# priors should matter). Run outermost so the fast small-n results come first.
NUM_SAMPLES_VALUES=(1000)
PRIOR_TYPES=(
    # forbid_edge_pairs
    # forbid_path_pairs
    # forbid_trek_pairs
    # exist_edge_pairs
    exist_path_pairs
    # exist_trek_pairs
    # mix
)
PRIOR_RATES=(0.5)
# Exist-path strength:
#   masked: PE-NOTEARS [1110] constraint b(W) * ReLU(eps - sum_{k=1}^d |W|^k),
#           edge threshold eps0 = W_THRESHOLD (same t as hard), path threshold
#           eps = 10, gamma = TAU = 1 (paper defaults). The paper's Soft baseline.
#   gate:   length-neutral gated walks, same constraint as NoCurl hard (ablation;
#           ends with long weak cycles at d40, see NOTES_hard_pipeline.md).
#   expm:   softplus + expm, nofloor (earlier Soft variant).
PATH_MEASURE="${PATH_MEASURE:-masked}"
GATE_SHARPNESS="${GATE_SHARPNESS:-100}"
# Gate switch point c (> derivative threshold 0.2 so sub-threshold edges give G ~ 0).
GATE_CENTER="${GATE_CENTER:-0.25}"
if [[ "${PATH_MEASURE}" == gate ]]; then
    # R counts gated paths (each on-edge ~1), so require nearly one full path.
    EPSILONS=(0.9)
elif [[ "${PATH_MEASURE}" == masked ]]; then
    # Path threshold of [1110] (default 10); the mask b(W) switches a pair off
    # once a thresholded path exists, so a large eps keeps sufficiency.
    EPSILONS=(10)
else
    EPSILONS=(0.05)
fi
# Sparsity: l1 (mean |derivative|) or mcp (quasi-MCP of Deng et al. 2024 on the
# RMS edge strength). lambda 0.035 = same slope at 0 as L1; d10 seed0 smoke
# tests ruled out 0.1 (worse F1 and held-out NLL) and hence 0.19.
PENALTY="${PENALTY:-mcp}"
MCP_DELTA="${MCP_DELTA:-0.2}"
LAMBDA1_VALUES=(0.035)
# L2 weight decay. Main setting n=1000: the soft no-prior held-out NLL tied 0.01 vs
# 0.001 on d10 (paired diff 0.047 < 1 se), so the rule picks the stronger 0.01
# (NOTEARS-MLP default). 0.001 is kept for the sensitivity appendix.
LAMBDA2_VALUES=(0.01)
# Data fit: l2 (squared loss) or nv (per-node Gaussian negative log-likelihood).
LOSS_TYPE="${LOSS_TYPE:-nv}"
TAU=1.0
W_THRESHOLD="${DERIVATIVE_THRESHOLD:-0.2}"
# Set to 1 to use the alternative path-existence formula.
COMPARE=0
mode=order_init
extra_args=()

if [[ "${COMPARE}" == 1 ]]; then
    mode+="_compare"
    extra_args+=(--compare)
fi
# Set to 1 to re-initialize collapsed prior-target MLPs once before the soft fit
# (same rule as NoCurl hard's REVIVE_DEAD_TARGETS).
REVIVE_DEAD_TARGETS="${REVIVE_DEAD_TARGETS:-1}"
revive_tag=""
if [[ "${REVIVE_DEAD_TARGETS}" == 1 ]]; then
    extra_args+=(--revive_dead_targets)
    revive_tag="_revive"
fi
measure_tag=""
extra_args+=(--path_measure "${PATH_MEASURE}")
if [[ "${PATH_MEASURE}" == gate ]]; then
    extra_args+=(--gate_sharpness "${GATE_SHARPNESS}" --gate_center "${GATE_CENTER}")
    measure_tag="_gate_s${GATE_SHARPNESS}_c${GATE_CENTER}"
elif [[ "${PATH_MEASURE}" == masked ]]; then
    measure_tag="_masked"
fi
penalty_tag=""
if [[ "${PENALTY}" == mcp ]]; then
    extra_args+=(--penalty mcp --mcp_delta "${MCP_DELTA}")
    penalty_tag="_mcp_delta${MCP_DELTA}"
fi
cd "${PROJECT_ROOT}"

run_experiment() {
    local output_dir="${PROJECT_ROOT}/nonlinear_${prior_type}_order_init"
    local stem="nonlinear_order_init_${prior_type}_${graph_type}${edge_factor}_d${d}_${sem_type}_n${num_samples}"
    stem+="_rate${prior_rate}_epsilon${epsilon}_seed${seed}_tau${TAU}_threshold${W_THRESHOLD}"
    stem+="_${mode}_${LOSS_TYPE}_unit_noise_lambda1${lambda1}_lambda2${lambda2}${penalty_tag}_derivative${revive_tag}${measure_tag}"
    local log_dir="${output_dir}/log"
    local result_file="${output_dir}/${stem}.json"
    local log_file="${log_dir}/${stem}.log"
    mkdir -p "${log_dir}"
    echo "Running nonlinear_order_init seed=${seed} d=${d} graph=${graph_type}${edge_factor} sem=${sem_type} prior=${prior_type} rate=${prior_rate} epsilon=${epsilon} lambda1=${lambda1} lambda2=${lambda2} n=${num_samples}"
    (
        "${PYTHON_BIN}" -u -m prior_notears.nonlinear_order_init \
            --seed "${seed}" \
            --num_nodes "${d}" \
            --num_edges_per_node "${edge_factor}" \
            --graph_type "${graph_type}" \
            --sem_type "${sem_type}" \
            --num_samples "${num_samples}" \
            --prior_type "${prior_type}" \
            --prior_rate "${prior_rate}" \
            --epsilon "${epsilon}" \
            --loss_type "${LOSS_TYPE}" \
            --lambda1 "${lambda1}" \
            --lambda2 "${lambda2}" \
            --tau "${TAU}" \
            --w_threshold "${W_THRESHOLD}" \
            --output "${result_file}" \
            "${extra_args[@]}"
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
                            for epsilon in "${EPSILONS[@]}"; do
                                for lambda1 in "${LAMBDA1_VALUES[@]}"; do
                                    for lambda2 in "${LAMBDA2_VALUES[@]}"; do
                                        run_experiment
                                    done
                                done
                            done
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
    echo "nonlinear_order_init: ${failed_jobs} experiment(s) failed. Check the logs." >&2
    exit 1
fi
echo "All nonlinear_order_init experiments completed."
