#!/usr/bin/env bash
# InplaceRsqrt 算子环境自检脚本
# 用法：bash scripts/check_env.sh

set -uo pipefail

fail() {
  echo "[FAIL] $1"
  exit 1
}

ok() { echo "[OK]   $1"; }

# 1. CANN 环境
CANN_PATH="${CANN_PATH:-${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}}"
if [ -d "${CANN_PATH}/include" ] && [ -d "${CANN_PATH}/lib64" ]; then
  ok "CANN toolkit: ${CANN_PATH}"
else
  fail "未找到 CANN toolkit（${CANN_PATH}）。请先 source set_env.sh 或设置 CANN_PATH"
fi

if [ -f "${CANN_PATH}/set_env.sh" ]; then
  ok "环境脚本存在: ${CANN_PATH}/set_env.sh"
else
  echo "[WARN] ${CANN_PATH}/set_env.sh 不存在，部分环境变量可能未注入"
fi

# 2. Kernel 编译工具
for tool in ccec_compiler ccexec; do
  found=""
  for dir in "${CANN_PATH}/bin" "${CANN_PATH}/tools/compiler/ascendc"; do
    if [ -x "${dir}/${tool}" ]; then found="${dir}/${tool}"; break; fi
  done
  if [ -n "${found}" ]; then
    ok "${tool}: ${found}"
  else
    echo "[WARN] ${tool} 未在常见路径找到，Kernel 编译可能失败（请按实际 CANN 版本调整 CMakeLists.txt 中的搜索路径）"
  fi
done

# 3. 构建工具
cmake --version >/dev/null 2>&1 \
  && ok "cmake: $(cmake --version | head -n1)" \
  || fail "未安装 cmake（需 >= 3.13.4）"
command -v make >/dev/null 2>&1 && ok "make 可用" || fail "未安装 make"

# 4. Python 与验证依赖
if command -v python3 >/dev/null 2>&1; then
  ok "python3: $(python3 --version 2>&1)"
  python3 -c "import numpy" 2>/dev/null \
    && ok "numpy 可用" \
    || echo "[WARN] 未安装 numpy（参考模式验证需要）"
  if python3 -c "import torch, torch_npu" 2>/dev/null; then
    ok "torch / torch_npu 可用（可进行 NPU 实测验证）"
  else
    echo "[WARN] 未安装 torch / torch_npu（跳过 NPU 实测，仅支持 --reference 模式）"
  fi
else
  echo "[WARN] 未找到 python3，跳过 Python 依赖检查"
fi

echo "环境自检完成。"
