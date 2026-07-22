#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
MAX_GROUPS=2000
CONCURRENCY="${LCOT2TREE_CONCURRENCY:-512}"
SESSION_NAME="lcot2tree-2000"
STATE_DIR="${LCOT2TREE_STATE_DIR:-${HOME:-/tmp}}"
LOG_PATH="${STATE_DIR}/${SESSION_NAME}.log"
STATUS_PATH="${STATE_DIR}/${SESSION_NAME}.status"

if (( $# > 0 )); then
  echo "This script takes no arguments; max_groups is fixed at ${MAX_GROUPS}." >&2
  exit 2
fi

SUBSETS=(
  "openr1-math"
  "acemath-mixed"
  "opencode-reasoning2"
  "general-agentbench"
)

if [[ -z "${DEEPSEEK_API_KEY:-}" ]]; then
  echo "DEEPSEEK_API_KEY is required." >&2
  exit 1
fi

if [[ "${LCOT2TREE_RUN_WORKER:-0}" != "1" ]]; then
  if ! command -v tmux >/dev/null 2>&1; then
    echo "tmux is required so the experiment survives SSH disconnection." >&2
    exit 1
  fi
  if tmux has-session -t "${SESSION_NAME}" 2>/dev/null; then
    echo "tmux session ${SESSION_NAME} is already running." >&2
    echo "Log: ${LOG_PATH}" >&2
    echo "Status: ${STATUS_PATH}" >&2
    exit 1
  fi
  if pgrep -f '[e]xp_lcot2tree_trace_pairs/(build|exp)\.py' >/dev/null 2>&1; then
    echo "Another LCoT2Tree experiment is already running." >&2
    exit 1
  fi

  mkdir -p "${STATE_DIR}"
  rm -f -- "${LOG_PATH}" "${STATUS_PATH}"
  worker_command="env LCOT2TREE_RUN_WORKER=1 LCOT2TREE_STATE_DIR=$(printf '%q' "${STATE_DIR}")"
  for variable in http_proxy https_proxy all_proxy no_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY NO_PROXY REASONING_TRACE_PAIRS_DATA_ROOT HF_HUB_OFFLINE TRANSFORMERS_OFFLINE LCOT2TREE_CONCURRENCY; do
    if [[ -v "${variable}" ]]; then
      worker_command+=" ${variable}=$(printf '%q' "${!variable}")"
    fi
  done
  worker_command+=" bash $(printf '%q' "${SCRIPT_DIR}/run.sh")"
  worker_command+=" >$(printf '%q' "${LOG_PATH}") 2>&1"

  tmux new-session -d -s "${SESSION_NAME}" \
    -e "DEEPSEEK_API_KEY=${DEEPSEEK_API_KEY}" \
    "${worker_command}"
  echo "Started ${SESSION_NAME} with max_groups=${MAX_GROUPS} per config."
  echo "Build concurrency: ${CONCURRENCY}"
  echo "Follow progress: tail -f ${LOG_PATH}"
  echo "Check status: cat ${STATUS_PATH}"
  echo "Attach session: tmux attach -t ${SESSION_NAME}"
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
OUTPUT_DIR="${REPO_ROOT}/experiment_outputs/exp_lcot2tree_trace_pairs"
for subset in "${SUBSETS[@]}"; do
  tree_path="${OUTPUT_DIR}/trees_${subset}.jsonl"
  if [[ -f "${tree_path}" ]]; then
    completed_count="$(awk 'NF { count++ } END { print count + 0 }' "${tree_path}")"
    if (( completed_count > MAX_GROUPS )); then
      echo "${tree_path} contains ${completed_count} groups, exceeding ${MAX_GROUPS}." >&2
      exit 1
    fi
  fi
done

cd "${REPO_ROOT}"
declare -a build_pids=()
declare -a build_logs=()
for subset in "${SUBSETS[@]}"; do
  build_log="${STATE_DIR}/${SESSION_NAME}-build-${subset}.log"
  build_logs+=("${build_log}")
  rm -f -- "${build_log}"
  echo "Starting LCoT2Tree build for ${subset}; log=${build_log}"
  (
    "${PYTHON}" -u "${SCRIPT_DIR}/build.py" \
      --subset "${subset}" \
      --max-groups "${MAX_GROUPS}" \
      --concurrency "${CONCURRENCY}" \
      > "${build_log}" 2>&1
  ) &
  build_pids+=("$!")
done

build_failed=0
for index in "${!build_pids[@]}"; do
  subset="${SUBSETS[$index]}"
  if wait "${build_pids[$index]}"; then
    echo "Completed LCoT2Tree build for ${subset}"
  else
    echo "LCoT2Tree build failed for ${subset}; log=${build_logs[$index]}" >&2
    build_failed=1
  fi
done
if (( build_failed != 0 )); then
  exit 1
fi

for subset in "${SUBSETS[@]}"; do
  echo "Training grouped OOF readers for ${subset}"
  "${PYTHON}" -u "${SCRIPT_DIR}/exp.py" --subset "${subset}"
  echo "Analyzing ${subset}"
  "${PYTHON}" -u "${SCRIPT_DIR}/analyze.py" --subset "${subset}"
done

echo "All requested configs are complete"
