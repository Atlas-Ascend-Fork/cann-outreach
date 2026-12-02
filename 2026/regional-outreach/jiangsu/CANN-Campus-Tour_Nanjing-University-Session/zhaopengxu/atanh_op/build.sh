#!/bin/bash
# atanh 自定义算子构建脚本（需在装有 CANN 的 Linux 机器上执行）
set -e

# 1. 加载 CANN 环境变量（路径按实际安装位置调整）
if [ -z "$ASCEND_HOME" ]; then
  if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
  else
    echo "请设置 ASCEND_HOME 或 source 对应的 set_env.sh" >&2
    exit 1
  fi
fi
ASCEND_INSTALL_PATH=${ASCEND_HOME}/ascend-toolkit

# 2. 编译
cmake -B build -DASCEND_INSTALL_PATH=${ASCEND_INSTALL_PATH}
cmake --build build -j"$(nproc)"

# 3. 收集产物（如本地 CANN 带官方自定义算子模板，
#    其 build.sh 的产物布局为准；此处按常见布局整理）
INSTALL_DIR=${ASCEND_HOME}/opp/custom_op/atanh
mkdir -p "${INSTALL_DIR}"
cp -f build/op_kernel/atanh.so "${INSTALL_DIR}/"
cp -f build/op_host/libatanh_host.so "${INSTALL_DIR}/"
cp -f build/op_graph/libatanh_graph.so "${INSTALL_DIR}/"
cp -rf op_proto "${INSTALL_DIR}/" 2>/dev/null || true

echo ""
echo "构建完成，产物已安装到: ${INSTALL_DIR}"
echo "使用 atc 编译模型时请加: --custom-opp-installed-dir=${ASCEND_HOME}/opp/custom_op"
