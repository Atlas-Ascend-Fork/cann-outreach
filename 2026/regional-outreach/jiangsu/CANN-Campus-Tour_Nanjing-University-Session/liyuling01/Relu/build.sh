#!/bin/bash
# ============================================================================
# Relu 自定义算子 - 构建入口脚本
#
# 用法：
#   bash build.sh                      # 完整构建：Host 库 + Kernel + 安装 + 打包
#   bash build.sh -t <target>          # 指定 cmake 构建目标，如 -t relu_kernel
#
# 环境要求：
#   已安装 CANN Toolkit 并配置环境变量（source set_env.sh），
#   即存在 ASCEND_HOME_PATH / BASE_LIBS_PATH / ASCEND_AICPU_PATH 之一。
# ============================================================================
set -e

# ---------------------------------------------------------------------------
# CANN 环境检测（与官方模板保持一致）
# ---------------------------------------------------------------------------
if [ -z "$BASE_LIBS_PATH" ]; then
  if [ -z "$ASCEND_HOME_PATH" ]; then
    if [ -z "$ASCEND_AICPU_PATH" ]; then
      echo "[ERROR] 请先配置 CANN 环境变量（如: source /usr/local/Ascend/ascend-toolkit/set_env.sh）"
      exit 1
    else
      export ASCEND_HOME_PATH=$ASCEND_AICPU_PATH
    fi
  fi
else
  export ASCEND_HOME_PATH=$BASE_LIBS_PATH
fi
echo "using ASCEND_HOME_PATH: $ASCEND_HOME_PATH"

script_path=$(realpath "$(dirname "$0")")

target=all
while getopts "t:" opt; do
  case $opt in
    t) target=$OPTARG ;;
    *) echo "用法: bash build.sh [-t <cmake target>]"; exit 1 ;;
  esac
done

# ---------------------------------------------------------------------------
# CMake 配置与构建
# ---------------------------------------------------------------------------
build_out=${script_path}/build_out
rm -rf ${build_out}
mkdir -p ${build_out}
cd ${build_out}

cmake .. -DCMAKE_BUILD_TYPE=Release \
         -DASCEND_CANN_PACKAGE_PATH=${ASCEND_HOME_PATH} \
         -Dvendor_name=customize \
         -DASCEND_COMPUTE_UNIT=ascend910b \
         -DCMAKE_INSTALL_PREFIX=${build_out}

echo "[INFO] 开始构建 (target: ${target}) ..."
cmake --build . --target ${target} -j$(nproc 2>/dev/null || echo 8)

# ---------------------------------------------------------------------------
# 安装到 build_out/packages/vendors/customize/
# ---------------------------------------------------------------------------
cmake --install .
if [ $? -ne 0 ]; then
  echo "[ERROR] 安装失败"
  exit 1
fi

# ---------------------------------------------------------------------------
# 生成 opp 包（tar.gz）
# ---------------------------------------------------------------------------
opp_dir=${build_out}/packages/vendors/customize
tar -czf ${build_out}/Relu_opp_$(uname -m).tar.gz -C ${opp_dir} .

echo ""
echo "[OK] 构建完成"
echo "  opp 包目录 : ${opp_dir}"
echo "  opp 压缩包 : ${build_out}/Relu_opp_$(uname -m).tar.gz"
echo ""
echo "后续步骤："
echo "  1. 部署算子包（可选）: 以 root 执行 ./install.sh 或参照 CANN 文档部署 vendors 目录"
echo "  2. 验证算子: 参考 README.md『验证方法』章节，运行 scripts/ 下的测试脚本"
