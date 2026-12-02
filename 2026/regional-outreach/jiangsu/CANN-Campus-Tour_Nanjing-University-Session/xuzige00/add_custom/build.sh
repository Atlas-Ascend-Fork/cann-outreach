#!/bin/bash
# build.sh - build entry for add_custom operator
set -e

# Get current script directory
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
build_dir="${script_dir}/build"
output_dir="${script_dir}/build_out"

# Default ascend environment path; override with ASCEND_CANN_PACKAGE_PATH if set
ASCEND_HOME_PATH="${ASCEND_CANN_PACKAGE_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"

usage() {
    echo "Usage: bash build.sh [-h] [-v]"
    echo "  -h  Show help"
    echo "  -v  Verbose output"
}

# Parse args
while getopts "hv" opt; do
    case $opt in
        h)
            usage
            exit 0
            ;;
        v)
            verbose=1
            ;;
        *)
            usage
            exit 1
            ;;
    esac
done

# Check CANN environment
if [ -z "$ASCEND_HOME_PATH" ]; then
    echo "ERROR: env 'ASCEND_HOME_PATH' is not set."
    exit 1
fi

if ! source "${ASCEND_HOME_PATH}/bin/setenv" --build; then
    echo "ERROR: failed to source ${ASCEND_HOME_PATH}/bin/setenv --build"
    exit 1
fi

echo "=================== Start building add_custom ==================="
echo "ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}"

# Clean previous build outputs
rm -rf "${build_dir}" "${output_dir}"
mkdir -p "${build_dir}"

# Configure and build with CMake
cd "${build_dir}"
if [ "$verbose" = "1" ]; then
    cmake -DCMAKE_BUILD_TYPE=Release .. -DCMAKE_VERBOSE_MAKEFILE=ON
    make -j$(nproc)
else
    cmake -DCMAKE_BUILD_TYPE=Release ..
    make -j$(nproc)
fi

mkdir -p "${output_dir}"
cp -f "${build_dir}"/*.zip "${output_dir}" 2>/dev/null || true
cp -f "${build_dir}"/*.so "${output_dir}" 2>/dev/null || true

echo "=================== Build add_custom successfully ==================="
echo "Output directory: ${output_dir}"
