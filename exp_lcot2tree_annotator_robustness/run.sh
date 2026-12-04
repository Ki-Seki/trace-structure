#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
MAX_GROUPS=150
CONCURRENCY="${LCOT2TREE_ROBUSTNESS_CONCURRENCY:-32}"
SESSION_NAME="lcot2tree-robustness-150"
STATE_DIR="${LCOT2TREE_ROBUSTNESS_STATE_DIR:-${HOME:-/tmp}}"
LOG_PATH="${STATE_DIR}/${SESSION_NAME}.log"
STATUS_PATH="${STATE_DIR}/${SESSION_NAME}.status"

if (( $# > 0 )); then
  echo "This script takes no arguments; max_groups is fixed at ${MAX_GROUPS}." >&2
  exit 2
fi

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  if [[ -f "${REPO_ROOT}/openai-key" ]]; then
    OPENAI_API_KEY="$(tr -d '[:space:]' < "${REPO_ROOT}/openai-key")"
    export OPENAI_API_KEY
  else
    echo "OPENAI_API_KEY is required." >&2
    exit 1
  fi
fi

if [[ "${LCOT2TREE_ROBUSTNESS_RUN_WORKER:-0}" != "1" ]]; then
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
  if pgrep -f '[e]xp_lcot2tree_annotator_robustness/(build|exp)\.py' >/dev/null 2>&1; then
    echo "Another annotator-robustness experiment is already running." >&2
    exit 1
  fi

  mkdir -p "${STATE_DIR}"
  rm -f -- "${LOG_PATH}" "${STATUS_PATH}"
  worker_command="env LCOT2TREE_ROBUSTNESS_RUN_WORKER=1"
  worker_command+=" LCOT2TREE_ROBUSTNESS_STATE_DIR=$(printf '%q' "${STATE_DIR}")"
  worker_command+=" LCOT2TREE_ROBUSTNESS_CONCURRENCY=$(printf '%q' "${CONCURRENCY}")"
  for variable in http_proxy https_proxy all_proxy no_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY NO_PROXY; do
    if [[ -v "${variable}" ]]; then
      worker_command+=" ${variable}=$(printf '%q' "${!variable}")"
    fi
  done
  worker_command+=" bash $(printf '%q' "${SCRIPT_DIR}/run.sh")"
  worker_command+=" >$(printf '%q' "${LOG_PATH}") 2>&1"

  tmux new-session -d -s "${SESSION_NAME}" \
    -e "OPENAI_API_KEY=${OPENAI_API_KEY}" \
    "${worker_command}"
  echo "Started ${SESSION_NAME} with max_groups=${MAX_GROUPS}."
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

cd "${REPO_ROOT}"
echo "Building GPT-5.4 annotations for the leading ${MAX_GROUPS} groups"
"${PYTHON}" -u "${SCRIPT_DIR}/build.py" \
  --max-groups "${MAX_GROUPS}" \
  --concurrency "${CONCURRENCY}"
echo "Retraining GATv2 readers and scoring swapped trees"
"${PYTHON}" -u "${SCRIPT_DIR}/exp.py"
echo "Analyzing annotator robustness"
"${PYTHON}" -u "${SCRIPT_DIR}/analyze.py"
echo "Annotator-robustness experiment and analysis are complete"
