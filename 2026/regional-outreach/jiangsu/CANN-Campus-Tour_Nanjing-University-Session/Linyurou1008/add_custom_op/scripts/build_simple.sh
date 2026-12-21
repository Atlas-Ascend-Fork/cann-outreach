#!/bin/bash
# add_custom operator quick build script
# Simple build without CMake for testing

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build_simple"

echo "=== Quick building add_custom operator ==="

mkdir -p "${BUILD_DIR}"

# Compile kernel
echo "Compiling kernel..."
${CXX:-g++} -std=c++17 -O2 -I${SCRIPT_DIR}/op_host -I${SCRIPT_DIR}/op_kernel \
    -c ${SCRIPT_DIR}/op_kernel/add_custom_kernel.cpp \
    -o ${BUILD_DIR}/add_custom_kernel.o

# Compile host
echo "Compiling host..."
${CXX:-g++} -std=c++17 -O2 -I${SCRIPT_DIR}/op_host -I${SCRIPT_DIR}/op_kernel \
    -c ${SCRIPT_DIR}/op_host/add_custom_op.cpp \
    -o ${BUILD_DIR}/add_custom_host.o

# Link
echo "Linking..."
${CXX:-g++} -shared -o ${BUILD_DIR}/libadd_custom.so \
    ${BUILD_DIR}/add_custom_kernel.o \
    ${BUILD_DIR}/add_custom_host.o

echo "=== Build complete ==="
echo "Output: ${BUILD_DIR}/libadd_custom.so"