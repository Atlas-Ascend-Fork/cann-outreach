#!/bin/bash
# =============================================================================
# add_custom operator - build entry script.
#
# Usage:
#   ./build.sh            # configure + build + package (default target=package)
#   ./build.sh binary     # configure + build the operator binary only
#   ./build.sh package    # configure + build + package
#
# Environment:
#   ASCEND_CANN_PACKAGE_PATH / ASCEND_HOME_PATH : CANN toolkit path
#   ASCEND_SOC_SERIES      : target AI processor series (default: ascend910b)
#   VENDOR_NAME            : operator package vendor name (default: customize)
# =============================================================================

script_path=$(realpath $(dirname $0))
cd "$script_path" || exit 1

# Locate the CANN toolkit path.
CANN_PATH="${ASCEND_CANN_PACKAGE_PATH:-${ASCEND_HOME_PATH:-/usr/local/Ascend/latest}}"

if ! command -v cmake >/dev/null 2>&1; then
    echo "[ERROR] cmake not found. Please install cmake (>= 3.19.0)."
    exit 1
fi
echo "[INFO] CANN package path = ${CANN_PATH}"

# Build target (default: package).
target="package"
if [ "$1"x != ""x ]; then target="$1"; fi

# Parallel job count.
if command -v nproc >/dev/null 2>&1; then
    jobs=$(nproc)
else
    jobs=4
fi

# Configure.
mkdir -p build_out
rm -rf build_out/*
cd build_out || exit 1

cmake .. \
    -DASCEND_CANN_PACKAGE_PATH="${CANN_PATH}" \
    -DASCEND_SOC_SERIES="${ASCEND_SOC_SERIES:-ascend910b}" \
    -Dvendor_name="${VENDOR_NAME:-customize}"
if [ $? -ne 0 ]; then
    echo "[ERROR] cmake configure failed."
    exit 1
fi

# Build.
cmake --build . --target "$target" -j"$jobs"
if [ $? -ne 0 ]; then
    echo "[ERROR] build failed."
    exit 1
fi

# After packaging, deploy the generated operator installation package.
if [ "$target" = "package" ] && ls cust*.run >/dev/null 2>&1; then
    echo "[INFO] Deploying the operator package ..."
    ./cust*.run
    if [ $? -ne 0 ]; then
        echo "[ERROR] deploy the operator package failed."
        exit 1
    fi
fi

echo "[INFO] Build done (target: ${target})."
