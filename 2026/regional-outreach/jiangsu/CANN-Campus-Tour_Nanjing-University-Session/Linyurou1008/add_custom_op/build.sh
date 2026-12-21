#!/bin/bash
# add_custom operator build script
# Usage: ./build.sh [build_type]
# build_type: Release (default) or Debug

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_TYPE="${1:-Release}"
BUILD_DIR="${SCRIPT_DIR}/build_${BUILD_TYPE}"
INSTALL_DIR="${SCRIPT_DIR}/output"

echo "=== Building add_custom operator (${BUILD_TYPE}) ==="
echo "Source: ${SCRIPT_DIR}"
echo "Build dir: ${BUILD_DIR}"
echo "Install dir: ${INSTALL_DIR}"

# Create build directory
mkdir -p "${BUILD_DIR}"
mkdir -p "${INSTALL_DIR}"

# Configure with CMake
cd "${BUILD_DIR}"
cmake "${SCRIPT_DIR}" \
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
    -DCMAKE_INSTALL_PREFIX="${INSTALL_DIR}"

# Build
make -j$(nproc)

# Install
make install

echo "=== Build complete ==="
echo "Artifacts installed to: ${INSTALL_DIR}"