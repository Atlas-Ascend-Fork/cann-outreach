#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    export ASCEND_HOME_PATH="/usr/local/Ascend/cann"
fi

bash "${PROJECT_DIR}/build.sh"

PACKAGE_PATH="$(find "${PROJECT_DIR}/build" -maxdepth 1 -name "custom_opp_*.run" -print -quit)"
if [[ -z "${PACKAGE_PATH}" ]]; then
    echo "Operator package was not generated."
    exit 1
fi

bash "${PACKAGE_PATH}" --install-path="${ASCEND_HOME_PATH}/opp"
echo "add_custom was installed under ${ASCEND_HOME_PATH}/opp"
