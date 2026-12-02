#!/usr/bin/env bash
# =============================================================================
# run_verify.sh — verification entry for the add_custom operator.
#
# It runs two DISTINCT checks and keeps them clearly separated:
#
#   1. host_check.py  — host-side reference (CPU). Verifies the math z = x + y.
#                       This does NOT run on the NPU and is not a NPU
#                       verification; it is only a reference / math check.
#
#   2. npu_test.py    — on-device (NPU) verification. Runs the operator on an
#                       Ascend device and compares the device output against
#                       the host reference. Requires an NPU + CANN env.
#
# Usage:
#   sh scripts/run_verify.sh                 # host check, then NPU test (if a device exists)
#   sh scripts/run_verify.sh host            # host-side reference only
#   sh scripts/run_verify.sh npu [N2] [N1]   # on-device NPU verification only
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"

MODE="${1:-all}"
N2="${2:-128}"
N1="${3:-1024}"

run_host() {
    echo "=========================================================="
    echo "[verify] (1/2) host-side reference check (CPU, NOT on NPU)"
    echo "=========================================================="
    python3 host_check.py "${N2}" "${N1}"
}

run_npu() {
    echo "=========================================================="
    echo "[verify] (2/2) on-device (NPU) verification"
    echo "=========================================================="
    # npu_test.py self-guards: it exits non-zero if no Ascend device is found,
    # so a host reference can never be mistaken for a NPU pass.
    python3 npu_test.py "${N2}" "${N1}"
}

case "${MODE}" in
    host)
        run_host
        ;;
    npu)
        run_npu
        ;;
    all)
        run_host
        echo
        run_npu
        ;;
    *)
        echo "[verify] unknown mode '${MODE}' (use: all | host | npu)" >&2
        exit 2
        ;;
esac
