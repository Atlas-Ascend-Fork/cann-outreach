#!/bin/bash
set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
BUILD_DIR=${SCRIPT_DIR}/build
OUTPUT_DIR=${SCRIPT_DIR}/output

rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"

cd "${BUILD_DIR}"
cmake .. -DCMAKE_INSTALL_PREFIX="${OUTPUT_DIR}"
make -j"$(nproc)"
make install

echo "op package installed to ${OUTPUT_DIR}"