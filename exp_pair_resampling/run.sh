#!/usr/bin/env bash
# Pair-selection sensitivity: rebuild the trace pairs under two alternative
# SHA-256 pair salts (same problems, different trace choices) and re-score
# SARL, TDA, and the simple baselines. LCoT2Tree is exempt because every
# resample would repeat the full annotation spend.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
MAX_GROUPS=2000
SESSION_NAME="pair-resampling"
STATE_DIR="${PAIR_RESAMPLING_STATE_DIR:-${HOME:-/tmp}}"
LOG_PATH="${STATE_DIR}/${SESSION_NAME}.log"
STATUS_PATH="${STATE_DIR}/${SESSION_NAME}.status"

SALT_TAGS=("v2" "v3")
SUBSETS=(
  "openr1-math"
  "acemath-mixed"
  "opencode-reasoning2"
  "general-agentbench"
)
BUILDERS=(
  "build_openr1.py"
  "build_acemath.py"
  "build_opencode.py"
  "build_agentbench.py"
)

if (( $# > 0 )); then
  echo "This script takes no arguments." >&2
  exit 2
fi

if [[ "${PAIR_RESAMPLING_RUN_WORKER:-0}" != "1" ]]; then
  if ! command -v tmux >/dev/null 2>&1; then
    echo "tmux is required so the experiment survives SSH disconnection." >&2
    exit 1
  fi
  if tmux has-session -t "${SESSION_NAME}" 2>/dev/null; then
    echo "tmux session ${SESSION_NAME} is already running." >&2
    exit 1
  fi

  mkdir -p "${STATE_DIR}"
  rm -f -- "${LOG_PATH}" "${STATUS_PATH}"
  worker_command="env PAIR_RESAMPLING_RUN_WORKER=1 PAIR_RESAMPLING_STATE_DIR=$(printf '%q' "${STATE_DIR}")"
  for variable in http_proxy https_proxy all_proxy no_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY NO_PROXY HF_TOKEN; do
    if [[ -v "${variable}" ]]; then
      worker_command+=" ${variable}=$(printf '%q' "${!variable}")"
    fi
  done
  worker_command+=" bash $(printf '%q' "${SCRIPT_DIR}/run.sh")"
  worker_command+=" >$(printf '%q' "${LOG_PATH}") 2>&1"

  tmux new-session -d -s "${SESSION_NAME}" "${worker_command}"
  echo "Started ${SESSION_NAME} (salts: ${SALT_TAGS[*]})."
  echo "Follow progress: tail -f ${LOG_PATH}"
  echo "Check status: cat ${STATUS_PATH}"
  exit 0
fi

write_final_status() {
  local exit_code=$?
  if (( exit_code == 0 )); then
    printf 'completed\n' > "${STATUS_PATH}"
  else
    printf 'failed:%d\n' "${exit_code}" > "${STATUS_PATH}"
  fi
}
trap write_final_status EXIT
printf 'running\n' > "${STATUS_PATH}"

PYTHON="${REPO_ROOT}/.venv/bin/python"
if [[ ! -x "${PYTHON}" ]]; then
  echo "Missing Python environment at ${PYTHON}" >&2
  exit 1
fi

export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

cd "${REPO_ROOT}"
DATA_ROOT="${SCRIPT_DIR}/data"
OUTPUT_ROOT="${REPO_ROOT}/experiment_outputs/exp_pair_resampling"
mkdir -p "${DATA_ROOT}" "${OUTPUT_ROOT}"

for tag in "${SALT_TAGS[@]}"; do
  salt="reasoning-trace-pairs-${tag}"
  snapshot_dir="${DATA_ROOT}/${tag}"
  echo "=== Building pair snapshot for salt ${salt}"
  for builder in "${BUILDERS[@]}"; do
    "${PYTHON}" -u "data_construction/${builder}" \
      --local-only \
      --pair-salt "${salt}" \
      --output-root "${snapshot_dir}"
  done

  echo "=== Scoring salt ${tag} with SARL, TDA, and simple baselines"
  for subset in "${SUBSETS[@]}"; do
    env REASONING_TRACE_PAIRS_SNAPSHOT="${snapshot_dir}" \
      SARL_TRACE_PAIRS_OUTPUT_DIR="${OUTPUT_ROOT}/${tag}/sarl" \
      "${PYTHON}" -u exp_sarl_trace_pairs/exp.py \
      --subset "${subset}" --max-groups "${MAX_GROUPS}"
    env REASONING_TRACE_PAIRS_SNAPSHOT="${snapshot_dir}" \
      TDA_TRACE_PAIRS_OUTPUT_DIR="${OUTPUT_ROOT}/${tag}/tda" \
      TDA_TEMP_ROOT="${HOME}/trace-structure-tmp/resampling-${tag}" \
      "${PYTHON}" -u exp_tda_trace_pairs/exp.py \
      --subset "${subset}" --max-groups "${MAX_GROUPS}"
    env REASONING_TRACE_PAIRS_SNAPSHOT="${snapshot_dir}" \
      SIMPLE_BASELINES_OUTPUT_DIR="${OUTPUT_ROOT}/${tag}/baselines" \
      "${PYTHON}" -u exp_simple_baselines_trace_pairs/exp.py \
      --subset "${subset}" --max-groups "${MAX_GROUPS}"
  done
done

echo "=== Analyzing rank stability across salts"
"${PYTHON}" -u "${SCRIPT_DIR}/analyze.py"
echo "Pair resampling sensitivity is complete"
