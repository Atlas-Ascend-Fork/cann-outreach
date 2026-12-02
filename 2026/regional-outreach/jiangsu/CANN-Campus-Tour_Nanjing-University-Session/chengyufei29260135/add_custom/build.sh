#!/bin/bash
# add_custom 算子构建入口
# 用法: bash build.sh [RUN_MODE]
#   RUN_MODE 可选:
#     -v / --verify    编译并在 Ascend 环境运行验证（默认仅编译）
# 环境: 需先 source CANN 的 set_env.sh（脚本会尝试自动加载）

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
RUN_MODE="${1:-build}"

# 自动加载 CANN 环境变量（路径按实际安装位置调整）
for env_file in \
    /usr/local/Ascend/ascend-toolkit/set_env.sh \
    /usr/local/Ascend/ascend-toolkit/latest/set_env.sh \
    "${HOME}/Ascend/ascend-toolkit/set_env.sh" \
    "${HOME}/Ascend/ascend-toolkit/latest/set_env.sh"; do
  if [ -f "${env_file}" ]; then
    # shellcheck disable=SC1090
    source "${env_file}"
    break
  fi
done

# 加载 CANN 自定义算子编译所需环境变量
if [ -d "${ASCEND_HOME_PATH}" ]; then
  source "${ASCEND_HOME_PATH}/bin/setenv.bash" 2>/dev/null || true
fi

echo "========== build add_custom =========="
cmake -B "${BUILD_DIR}" -S "${SCRIPT_DIR}" -DCMAKE_BUILD_TYPE=Release
cmake --build "${BUILD_DIR}" -j8

echo "========== build done =========="
echo "输出目录: ${BUILD_DIR}"

if [ "${RUN_MODE}" = "-v" ] || [ "${RUN_MODE}" = "--verify" ]; then
  echo "========== run verify =========="
  bash "${SCRIPT_DIR}/scripts/run.sh"
fi
