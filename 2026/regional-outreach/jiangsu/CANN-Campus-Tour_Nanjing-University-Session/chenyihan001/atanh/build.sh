#!/bin/bash
# atanh custom operator build script (run on the Linux machine with CANN installed)
#
# Usage:  ./build.sh [SOC]
# Example: ./build.sh Ascend910B1
set -e

SOC_VERSION=${1:-Ascend910B1}
export ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}

echo "ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}"
echo "SOC_VERSION      = ${SOC_VERSION}"

mkdir -p build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DSOC_VERSION=${SOC_VERSION}
make -j"$(nproc)"

echo ""
echo "Build done. Outputs:"
ls -lh kernel/atanh.o libcust_atanh_host.so
