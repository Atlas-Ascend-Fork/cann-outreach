#!/bin/bash
# build.sh — build the GMM E-step operator simulation (CPU, AVX2/FMA).
# No CANN toolchain required. Usage: ./build.sh [--run]
set -e
cd "$(dirname "$0")"
mkdir -p build

# locate g++ (MinGW-W64 installed via winget WinLibs, or any g++ on PATH)
GP=""
for c in g++ x86_64-w64-mingw32-g++; do
  command -v "$c" >/dev/null 2>&1 && GP="$c" && break
done
if [ -z "$GP" ]; then
  GP=$(find "$LOCALAPPDATA/Microsoft/WinGet/Packages" -name "g++.exe" 2>/dev/null | head -1)
fi
[ -z "$GP" ] && { echo "ERROR: g++ not found"; exit 1; }

echo "compiler: $GP"
"$GP" -O3 -mavx2 -mfma -std=c++17 -Iop_kernel -Iop_host \
  op_kernel/gmm_estep.cpp \
  op_host/gmm_estep_tiling.cpp \
  scripts/gmm_estep_bench.cpp \
  -o build/gmm_estep_bench.exe

echo "build OK -> build/gmm_estep_bench.exe"
if [ "$1" = "--run" ]; then
  shift
  ./build/gmm_estep_bench.exe "$@"
fi
