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
SEEDS=({0..9})
# NODE_COUNTS=(10 20 30 40 50)
NODE_COUNTS=(20 30 50)  # d10 n1000 lambda2=0.01 done (init + resit orders)
# Optional explicit "d:seed" list. When non-empty it replaces the
# SEEDS x NODE_COUNTS grid. Small-graph revive checks used:
# "10:0" "10:1" "10:2" "10:4" "20:3" "20:7" "20:9"
RUN_PAIRS=()
if (( ${#RUN_PAIRS[@]} == 0 )); then
    for seed in "${SEEDS[@]}"; do
        for d in "${NODE_COUNTS[@]}"; do
            RUN_PAIRS+=("${d}:${seed}")
        done
    done
fi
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
# Exist-path strength: expm (softplus + expm, nofloor) or gate ((I-G)^-1 - I).
PATH_MEASURE="${PATH_MEASURE:-gate}"
GATE_SHARPNESS="${GATE_SHARPNESS:-100}"
# Gate switch point c (> derivative threshold 0.2 so sub-threshold edges give G ~ 0).
GATE_CENTER="${GATE_CENTER:-0.25}"
# Set to 1 to re-initialize collapsed prior-target MLPs before the AL fit.
REVIVE_DEAD_TARGETS="${REVIVE_DEAD_TARGETS:-1}"
if [[ "${PATH_MEASURE}" == gate ]]; then
    # R counts gated paths (each on-edge ~1), so require nearly one full path.
    EPSILONS=(0.9)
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
OP=hard  # soft or hard
mode="${OP}"
extra_args=(--op "${OP}" --path_measure "${PATH_MEASURE}")
measure_tag=""
# Step-1 causal order: init (our order-guided initialization) and/or resit
# (read from the RESIT result of the same seed, see run_nonlinear_resit.sh).
ORDER_SOURCES=(resit)  # d10: resit order 0.710 vs own order 0.695; use resit as default
# Step-2 theta: order_fit = default NOTEARS-MLP fitted under the order without
# priors, warm start of the prior AL (step 3). projected = earlier variant
# (only with ORDER_SOURCES=(init); writes the old file names).
THETA_INIT="${THETA_INIT:-order_fit}"
RESIT_ALPHA=0.01
RESIT_MAX_DEPTH=4
if [[ "${PATH_MEASURE}" == gate ]]; then
    extra_args+=(--gate_sharpness "${GATE_SHARPNESS}" --gate_center "${GATE_CENTER}")
    measure_tag="_gate_s${GATE_SHARPNESS}_c${GATE_CENTER}"
fi
if [[ "${REVIVE_DEAD_TARGETS}" == 1 ]]; then
    extra_args+=(--revive_dead_targets)
    measure_tag+="_revive"
fi

if [[ "${COMPARE}" == 1 ]]; then
    mode+="_compare"
    extra_args+=(--compare)
fi
penalty_tag=""
if [[ "${PENALTY}" == mcp ]]; then
    extra_args+=(--penalty mcp --mcp_delta "${MCP_DELTA}")
    penalty_tag="_mcp_delta${MCP_DELTA}"
fi
cd "${PROJECT_ROOT}"

run_experiment() {
    local output_dir="${PROJECT_ROOT}/nonlinear_nocurl_${prior_type}"
    local stem="nonlinear_nocurl_${prior_type}_${graph_type}${edge_factor}_d${d}_${sem_type}_n${num_samples}"
    stem+="_rate${prior_rate}_epsilon${epsilon}_seed${seed}_tau${TAU}_threshold${W_THRESHOLD}"
    stem+="_${mode}_${LOSS_TYPE}_unit_noise_lambda1${lambda1}_lambda2${lambda2}${penalty_tag}_mlp_derivative_order_init_fixed_p${measure_tag}"
    local order_args=(--order_source "${order_source}" --theta_init "${THETA_INIT}")
    if [[ "${order_source}" != init || "${THETA_INIT}" != projected ]]; then
        stem+="_order${order_source}_${THETA_INIT}"
    fi
    if [[ "${order_source}" == resit ]]; then
        # RESIT results live in nonlinear_resit_<prior> (as written by
        # run_nonlinear_resit.sh) or in a renamed nonlinear_resit_<prior>_<n>;
        # the first directory holding this seed's file is used. RESIT_DIR overrides.
        local resit_name="nonlinear_resit_${prior_type}_${graph_type}${edge_factor}_d${d}_${sem_type}_n${num_samples}"
        resit_name+="_rate${prior_rate}_seed${seed}_alpha${RESIT_ALPHA}_rf_depth${RESIT_MAX_DEPTH}.json"
        local order_file="" resit_dir
        for resit_dir in ${RESIT_DIR:-"${PROJECT_ROOT}/nonlinear_resit_${prior_type}" "${PROJECT_ROOT}/nonlinear_resit_${prior_type}_${num_samples}"}; do
            if [[ -s "${resit_dir}/${resit_name}" ]]; then
                order_file="${resit_dir}/${resit_name}"
                break
            fi
        done
        [[ -n "${order_file}" ]] || order_file="${PROJECT_ROOT}/nonlinear_resit_${prior_type}/${resit_name}"
        if [[ ! -s "${order_file}" ]]; then
            echo "Missing RESIT result for the order: ${order_file}" >&2
            failed_jobs=$((failed_jobs + 1))
            return 0
        fi
        order_args+=(--order_file "${order_file}")
    fi
    local log_dir="${output_dir}/log"
    local result_file="${output_dir}/${stem}.json"
    local log_file="${log_dir}/${stem}.log"
    mkdir -p "${log_dir}"
    echo "Running nonlinear_nocurl seed=${seed} d=${d} graph=${graph_type}${edge_factor} sem=${sem_type} prior=${prior_type} rate=${prior_rate} epsilon=${epsilon} lambda1=${lambda1} lambda2=${lambda2} n=${num_samples} order=${order_source}"
    (
        "${PYTHON_BIN}" -u -m prior_notears.nonlinear_nocurl \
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
            "${order_args[@]}" \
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
    for run_pair in "${RUN_PAIRS[@]}"; do
        d="${run_pair%%:*}"
        seed="${run_pair##*:}"
        {
            for graph_setting in "${GRAPH_SETTINGS[@]}"; do
                graph_type="${graph_setting%%:*}"
                edge_factor="${graph_setting##*:}"
                for sem_type in "${SEM_TYPES[@]}"; do
                    for prior_type in "${PRIOR_TYPES[@]}"; do
                        for prior_rate in "${PRIOR_RATES[@]}"; do
                            for epsilon in "${EPSILONS[@]}"; do
                                for lambda1 in "${LAMBDA1_VALUES[@]}"; do
                                    for lambda2 in "${LAMBDA2_VALUES[@]}"; do
                                        for order_source in "${ORDER_SOURCES[@]}"; do
                                            run_experiment
                                        done
                                    done
                                done
                            done
                        done
                    done
                done
            done
        }
    done
done

while (( ${#pids[@]} > 0 )); do
    wait_for_one
done
if (( failed_jobs )); then
    echo "nonlinear_nocurl: ${failed_jobs} experiment(s) failed. Check the logs." >&2
    exit 1
fi
echo "All nonlinear_nocurl experiments completed."
