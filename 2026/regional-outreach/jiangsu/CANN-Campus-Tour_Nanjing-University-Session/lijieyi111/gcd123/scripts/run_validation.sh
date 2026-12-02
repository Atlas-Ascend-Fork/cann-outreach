#!/usr/bin/env bash
#
# Offline validation.  This does not require a CANN installation or an NPU.
#
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
PYTHON="${PYTHON:-python3}"

if ! command -v "$PYTHON" >/dev/null 2>&1; then
    echo "error: $PYTHON was not found; set PYTHON to a Python 3 interpreter" >&2
    exit 1
fi

export PYTHONDONTWRITEBYTECODE=1

echo "[1/3] Project structure audit"
"$PYTHON" -B "$ROOT_DIR/scripts/check_project.py"

echo "[2/3] Float16/reference self-test"
"$PYTHON" -B "$ROOT_DIR/scripts/selftest_reference.py"

echo "[3/3] Test-data generation and comparator smoke test"
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/gcd123_validation.XXXXXX")"
cleanup() {
    case "$TMP_DIR" in
        */gcd123_validation.*) rm -rf -- "$TMP_DIR" ;;
        *) echo "warning: refusing to remove unexpected path: $TMP_DIR" >&2 ;;
    esac
}
trap cleanup EXIT

"$PYTHON" -B "$ROOT_DIR/scripts/gen_testdata.py" --out "$TMP_DIR"

shopt -s nullglob
expected_files=("$TMP_DIR"/case_*_expected.bin)
if [[ ${#expected_files[@]} -eq 0 ]]; then
    echo "error: no expected files were generated" >&2
    exit 1
fi

# Feed the reference outputs back through the verifier.  This checks the
# generator, metadata and comparator as a closed loop without pretending to
# execute the NPU kernel.
for expected in "${expected_files[@]}"; do
    actual="${expected%_expected.bin}_out.bin"
    cp -f -- "$expected" "$actual"
done

"$PYTHON" -B "$ROOT_DIR/scripts/verify_result.py" \
    --case-dir "$TMP_DIR" \
    --actual-dir "$TMP_DIR" \
    --verbose

echo
echo "PASS: all offline checks completed"
