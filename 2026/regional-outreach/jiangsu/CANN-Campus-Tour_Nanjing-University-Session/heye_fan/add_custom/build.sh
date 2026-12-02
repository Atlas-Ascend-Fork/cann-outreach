#!/bin/bash
# add_custom 算子构建入口
# 用法：bash build.sh
# 说明：需在安装了 CANN Toolkit 的 Linux 环境下执行，
#       且已 source CANN 环境变量（setenv.bash 或 CANN_ENV_MAP）。

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
CMAKE_MIN_VERSION="3.16"

# 检查 cmake 版本
check_cmake_version()
{
    local version
    version=$(cmake -version | head -n 1 | awk '{print $3}')
    if [ "$(printf '%s\n' "${CMAKE_MIN_VERSION}" "${version}" | sort -V | head -n 1)" != "${CMAKE_MIN_VERSION}" ]; then
        echo "[ERROR] cmake version ${version} is too low, required >= ${CMAKE_MIN_VERSION}."
        exit 1
    fi
}

check_cmake_version

# 配置并编译
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

cmake -DCMAKE_BUILD_TYPE=Release ..
make -j$(nproc)

echo "[INFO] build success. Output: ${BUILD_DIR}"
