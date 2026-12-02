#!/usr/bin/env bash
# atanh 算子构建入口
#
# 用法：
#   ./build.sh                                  # 默认构建（标准 CANN 安装路径 + Ascend910B）
#   CANN_PACKAGE_PATH=/your/cann ./build.sh     # 指定 CANN 工具链路径
#   CANN_SOC_VERSION=Ascend910B ./build.sh      # 指定目标芯片型号
#
# 流程：
#   1. 读取 / 加载 CANN 环境变量；
#   2. 在 build/ 下执行 cmake 配置 + make 编译；
#   3. make install 将 Host 库与 Kernel .o 安装到 CANN custom 算子目录。

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 1. CANN 工具链路径（默认标准安装位置）
CANN_PACKAGE_PATH="${CANN_PACKAGE_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"
# 2. 目标昇腾芯片型号
CANN_SOC_VERSION="${CANN_SOC_VERSION:-Ascend910B}"

echo "[build] CANN_PACKAGE_PATH = ${CANN_PACKAGE_PATH}"
echo "[build] CANN_SOC_VERSION  = ${CANN_SOC_VERSION}"

# 3. 加载 CANN 环境（若 set_env.sh 存在）
if [ -f "${CANN_PACKAGE_PATH}/set_env.sh" ]; then
    # shellcheck disable=SC1091
    source "${CANN_PACKAGE_PATH}/set_env.sh"
else
    echo "[build][warn] 未找到 ${CANN_PACKAGE_PATH}/set_env.sh，跳过环境加载"
fi

# 4. 配置 + 编译
BUILD_DIR="${SCRIPT_DIR}/build"
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"
cmake "${SCRIPT_DIR}" \
    -DCANN_PACKAGE_PATH="${CANN_PACKAGE_PATH}" \
    -DCANN_SOC_VERSION="${CANN_SOC_VERSION}"
make -j"$(nproc 2>/dev/null || echo 4)"

# 5. 安装
make install

echo "[build] atanh 算子构建完成。"
