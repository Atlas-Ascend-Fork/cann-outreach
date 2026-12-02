#!/usr/bin/env bash
set -euo pipefail

if (( $# != 1 )); then
    printf 'Usage: bash scripts/verify.sh /path/to/add_custom_demo\n' >&2
    exit 2
fi
if [[ ! -f "$1" || ! -x "$1" ]]; then
    printf 'Executable missing or not executable: %s\n' "$1" >&2
    exit 2
fi
binary="$(realpath -- "$1")"

run_case() {
    local rows="$1" cols="$2" result
    result="$("$binary" "$rows" "$cols")"
    printf '%s\n' "$result"
    if [[ "$result" != "add_custom OK [$rows,$cols] elements=$((rows * cols))" ]]; then
        printf 'Unexpected verification output for [%s,%s].\n' "$rows" "$cols" >&2
        return 1
    fi
}

run_case 0 67
run_case 1 1
run_case 1 15
run_case 1 16
run_case 1 17
run_case 1 1024
run_case 1 1025
run_case 33 67
run_case 1 8193

if invalid_result="$("$binary" -1 16 2>&1)"; then
    printf 'Expected a negative dimension to fail.\n' >&2
    exit 1
fi
if [[ "$invalid_result" != *'shape axes must be non-negative decimal integers'* ]]; then
    printf 'Unexpected diagnostic for a negative dimension: %s\n' "$invalid_result" >&2
    exit 1
fi
printf 'Verification passed for 9 valid shapes and 1 invalid shape.\n'
