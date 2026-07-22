#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
MAX_GROUPS=2000
PYTHON="${PYTHON:-${REPO_ROOT}/.venv/bin/python}"

if (( $# > 0 )); then
  echo "This script takes no arguments; max_groups is fixed at ${MAX_GROUPS}." >&2
  exit 2
fi
if [[ ! -x "${PYTHON}" ]]; then
  echo "Missing Python interpreter: ${PYTHON}" >&2
  exit 1
fi

SUBSETS=(
  "openr1-math"
  "acemath-mixed"
  "opencode-reasoning2"
  "general-agentbench"
)

EXP_ARGS=(--max-groups "${MAX_GROUPS}")
if [[ "${OVERWRITE:-0}" == "1" ]]; then
  EXP_ARGS+=(--overwrite)
fi

cd "${REPO_ROOT}"
for subset in "${SUBSETS[@]}"; do
  echo "Running fixed simple baselines for ${subset} with max_groups=${MAX_GROUPS}"
  "${PYTHON}" -u "${SCRIPT_DIR}/exp.py" \
    --subset "${subset}" \
    "${EXP_ARGS[@]}"
  echo "Analyzing ${subset}"
  "${PYTHON}" -u "${SCRIPT_DIR}/analyze.py" --subset "${subset}"
done
echo "Simple baseline grouped OOF experiment completed"
