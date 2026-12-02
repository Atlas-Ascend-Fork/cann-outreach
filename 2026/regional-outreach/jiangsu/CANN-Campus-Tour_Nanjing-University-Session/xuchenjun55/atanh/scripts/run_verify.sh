#!/bin/bash
# Helper around scripts/verify_atanh.py and scripts/gen_data.py.
# Default is an offline check that does not compile or run the operator on NPU.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="${1:-offline}"
if [[ $# -gt 0 ]]; then
    shift
fi

if ! command -v python3 >/dev/null 2>&1; then
    echo "ERROR: python3 is required" >&2
    exit 1
fi

if ! python3 -c "import numpy" >/dev/null 2>&1; then
    echo "ERROR: NumPy is required. Install with: python3 -m pip install numpy" >&2
    exit 1
fi

case "${MODE}" in
    offline)
        python3 "${SCRIPT_DIR}/verify_atanh.py" offline "$@"
        ;;
    gen)
        python3 "${SCRIPT_DIR}/gen_data.py" "$@"
        ;;
    compare)
        python3 "${SCRIPT_DIR}/verify_atanh.py" compare "$@"
        ;;
    -h|--help|help)
        cat <<'HELP'
Usage:
  ./scripts/run_verify.sh              # offline formula + tiling check (default)
  ./scripts/run_verify.sh offline [--shape 2,3,5,7]
  ./scripts/run_verify.sh gen [--shape 2,3,5,7] [--out-dir ./data]
  ./scripts/run_verify.sh compare --output output.bin --golden golden.bin

On-device (after ./build.sh and installing custom_opp_*.run):
  1. ./scripts/run_verify.sh gen --out-dir ./data --shape 2,3,5,7
  2. Run the operator with input data/input_x.bin, write data/output.bin
  3. ./scripts/run_verify.sh compare --output ./data/output.bin --golden ./data/golden.bin
HELP
        ;;
    *)
        echo "Unknown mode: ${MODE}" >&2
        echo "Use: offline | gen | compare | help" >&2
        exit 1
        ;;
esac
