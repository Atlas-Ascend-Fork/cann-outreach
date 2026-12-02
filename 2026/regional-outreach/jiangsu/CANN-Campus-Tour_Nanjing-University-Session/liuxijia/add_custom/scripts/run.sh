#!/usr/bin/env bash
# =============================================================================
# run.sh - run the add_custom verification (see gen_and_verify.py).
#
# Usage:
#   ./scripts/run.sh                        # default shape [4, 256]
#   ./scripts/run.sh --n2 2 --n1 333        # odd inner dim (exercises the
#                                           # partial trailing-vector path)
#   ./scripts/run.sh --out-dir ./data       # also save the test tensors
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Source the CANN environment when available (required for an on-device run).
ASCEND_HOME="${ASCEND_HOME:-/usr/local/Ascend/ascend-toolkit/latest}"
if [[ -f "${ASCEND_HOME}/set_env.bash" ]]; then
    # shellcheck disable=SC1091
    source "${ASCEND_HOME}/set_env.bash"
fi

exec python3 "${SCRIPT_DIR}/gen_and_verify.py" "$@"
