#!/usr/bin/env bash
#
# Static delivery check for the add_custom project.
# It verifies structure, required files, forbidden Git metadata/artifacts, and a
# few implementation markers. It does not compile or execute the operator.
#
set -eo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
errors=0

fail() {
    echo "[FAIL] $*"
    errors=$((errors + 1))
}

pass() {
    echo "[OK]   $*"
}

echo "== add_custom project verification =="
echo "Root: $ROOT_DIR"

expected_root=(
    "CMakeLists.txt"
    "README.md"
    "build.sh"
    "op_host"
    "op_kernel"
    "scripts"
)

mapfile -t actual_root < <(find "$ROOT_DIR" -mindepth 1 -maxdepth 1 -printf '%f\n' | sort)
expected_sorted="$(printf '%s\n' "${expected_root[@]}" | sort | tr '\n' ' ')"
actual_sorted="$(printf '%s\n' "${actual_root[@]}" | tr '\n' ' ')"

if [[ "$actual_sorted" == "$expected_sorted" ]]; then
    pass "root contains exactly the six required entries"
else
    fail "root entries differ from the required six"
    echo "       expected: $expected_sorted"
    echo "       actual  : $actual_sorted"
fi

required_files=(
    "CMakeLists.txt"
    "build.sh"
    "README.md"
    "op_host/CMakeLists.txt"
    "op_host/add_custom.cpp"
    "op_host/add_custom_tiling.h"
    "op_kernel/CMakeLists.txt"
    "op_kernel/add_custom.cpp"
    "scripts/check_env.sh"
    "scripts/verify_project.sh"
)

for rel in "${required_files[@]}"; do
    if [[ -f "$ROOT_DIR/$rel" ]]; then
        pass "found $rel"
    else
        fail "missing $rel"
    fi
done

git_meta="$(find "$ROOT_DIR" \( -name '.git' -o -name '.gitignore' \
    -o -name '.gitattributes' -o -name '.gitmodules' -o -name '.gitkeep' \) -print)"
if [[ -z "$git_meta" ]]; then
    pass "no Git metadata or Git ignore/keep files"
else
    fail "Git metadata found:"
    echo "$git_meta"
fi

bad_dirs="$(find "$ROOT_DIR" -type d \( -name 'build' -o -name 'build_out' \
    -o -name '__pycache__' -o -name '.cache' \) -print)"
if [[ -z "$bad_dirs" ]]; then
    pass "no build/cache directories"
else
    fail "build/cache directories found:"
    echo "$bad_dirs"
fi

bad_files="$(find "$ROOT_DIR" -type f \( -name '*.o' -o -name '*.so' \
    -o -name '*.run' -o -name '*.log' -o -name '*.zip' -o -name '*.tar' \
    -o -name '*.tar.gz' -o -name '*.tgz' -o -name '*.7z' \) -print)"
if [[ -z "$bad_files" ]]; then
    pass "no compiled artifacts, logs, or archives"
else
    fail "compiled artifacts/logs/archives found:"
    echo "$bad_files"
fi

check_marker() {
    local file="$1"
    local pattern="$2"
    local label="$3"
    if grep -qE "$pattern" "$ROOT_DIR/$file"; then
        pass "$label"
    else
        fail "$label (marker '$pattern' not found in $file)"
    fi
}

check_marker "op_host/add_custom.cpp" "OP_ADD\\(AddCustom\\)" "host registers AddCustom"
check_marker "op_host/add_custom.cpp" "DT_FLOAT16" "host declares float16"
check_marker "op_host/add_custom.cpp" "SetInferShape" "host sets InferShape"
check_marker "op_host/add_custom.cpp" "SetInferDataType" "host sets InferDataType"
check_marker "op_host/add_custom_tiling.h" "AddCustomTilingData" "shared tiling struct exists"
check_marker "op_kernel/add_custom.cpp" "DataCopyPad" "kernel handles unaligned/tail copies"
check_marker "op_kernel/add_custom.cpp" "TILE_DATA_NUM" "kernel defines tiling chunk"
check_marker "README.md" "build.sh" "README documents build command"
check_marker "README.md" "aclnnAddCustom" "README documents aclnn verification"

if [[ "$errors" -ne 0 ]]; then
    echo
    echo "Verification failed with $errors error(s)."
    exit 1
fi

echo
echo "Verification passed. The project is structurally ready for build."
