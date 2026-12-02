#!/usr/bin/env bash
# Build entry for the gcd123 AscendC operator.
#
#   ./build.sh                     configure + build (Release)
#   ./build.sh --clean             drop build/ and build_out/ first
#   ./build.sh -DCCE_ARCH=...      extra CMake options are forwarded verbatim
#
# ASCEND_HOME_PATH selects the CANN toolkit; when unset, CMake falls back to
# /usr/local/Ascend/ascend-toolkit/latest.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${ROOT_DIR}/build"
OUT_DIR="${ROOT_DIR}/build_out"

usage() {
  sed -n '2,9p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

CLEAN=0
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --clean) CLEAN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

cd "${ROOT_DIR}"

if [[ ${CLEAN} -eq 1 ]]; then
  rm -rf "${BUILD_DIR}" "${OUT_DIR}"
fi

JOBS="$( (nproc 2>/dev/null) || (sysctl -n hw.ncpu 2>/dev/null) || echo 4 )"

cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release \
      ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
cmake --build "${BUILD_DIR}" --parallel "${JOBS}"

echo
echo "Build finished. Artifacts under ${OUT_DIR}:"
if [[ -d "${OUT_DIR}" ]] && [[ -n "$(find "${OUT_DIR}" -type f -print -quit)" ]]; then
  find "${OUT_DIR}" -maxdepth 2 -type f | sed 's|^|  |'
else
  echo "  (none — check the ccec warning printed by CMake)"
fi
