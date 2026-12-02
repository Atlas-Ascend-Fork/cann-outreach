#!/bin/bash
# ============================================================================
# CANN 环境自检
# ----------------------------------------------------------------------------
# 用法：
#   bash scripts/check_env.sh               打印检查结果（缺失项返回非 0）
#   eval "$(bash scripts/check_env.sh --print-env)"   输出可 eval 的变量赋值
# ============================================================================
set -uo pipefail

PRINT_ENV=0
if [ "${1:-}" = "--print-env" ]; then
  PRINT_ENV=1
fi

say() { [ "${PRINT_ENV}" -eq 1 ] || echo "$@"; }
ok() { say "  [ OK ] $*"; }
miss() { echo "  [MISS] $*" >&2; }

FAIL=0

# ---------------------------------------------------------------------------
# 1) CANN 安装路径
# ---------------------------------------------------------------------------
if [ -z "${ASCEND_HOME_PATH:-}" ]; then
  for candidate in /usr/local/Ascend/ascend-toolkit/latest /usr/local/Ascend/latest; do
    if [ -d "${candidate}" ]; then
      export ASCEND_HOME_PATH="${candidate}"
      break
    fi
  done
fi

if [ -z "${ASCEND_HOME_PATH:-}" ] || [ ! -d "${ASCEND_HOME_PATH}" ]; then
  miss "ASCEND_HOME_PATH 未设置或目录不存在，请先 source <CANN安装目录>/set_env.sh"
  exit 1
fi
ok "ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}"

# ---------------------------------------------------------------------------
# 2) 定位 ACL / CANN 头文件目录（按 CPU 架构分目录）
# ---------------------------------------------------------------------------
ARCH=$(uname -m)
case "${ARCH}" in
  aarch64|arm64) PKG_DIR_NAME="aarch64-linux" ;;
  *)             PKG_DIR_NAME="x86_64-linux" ;;
esac
PKG_DIR="${ASCEND_HOME_PATH}/${PKG_DIR_NAME}"

ACL_INC_DIR=""
for candidate in "${ASCEND_HOME_PATH}/include" "${PKG_DIR}/include"; do
  if [ -f "${candidate}/acl/acl.h" ]; then
    ACL_INC_DIR="${candidate}"
    break
  fi
done
[ -n "${ACL_INC_DIR}" ] && ok "ACL 头文件: ${ACL_INC_DIR}" || miss "找不到 acl/acl.h（试过 ${ASCEND_HOME_PATH}/include 与 ${PKG_DIR}/include）"

ACL_LIB_DIR=""
for candidate in "${ASCEND_HOME_PATH}/lib64" "${PKG_DIR}/lib64"; do
  if [ -e "${candidate}/libascendcl.so" ]; then
    ACL_LIB_DIR="${candidate}"
    break
  fi
done
[ -n "${ACL_LIB_DIR}" ] && ok "ACL 库: ${ACL_LIB_DIR}" || miss "找不到 libascendcl.so（试过 ${ASCEND_HOME_PATH}/lib64 与 ${PKG_DIR}/lib64）"

# ---------------------------------------------------------------------------
# 3) 构建 / 验证工具链
# ---------------------------------------------------------------------------
if command -v cmake >/dev/null 2>&1; then
  ok "cmake: $(cmake --version | head -1)"
else
  miss "cmake 未安装（>= 3.16）"
fi

if command -v g++ >/dev/null 2>&1; then
  ok "g++: $(g++ --version | head -1)"
else
  miss "g++ 未安装"
fi

if command -v atc >/dev/null 2>&1; then
  ok "atc: $(command -v atc)"
else
  miss "atc 未找到（生成单算子 om 需要它）"
fi

if command -v python3 >/dev/null 2>&1; then
  ok "python3: $(python3 --version 2>&1)"
  if python3 -c "import numpy" >/dev/null 2>&1; then
    ok "numpy: $(python3 -c 'import numpy; print(numpy.__version__)')"
  else
    miss "python3 缺少 numpy（pip install numpy）"
  fi
else
  miss "python3 未安装"
fi

if command -v npu-smi >/dev/null 2>&1; then
  ok "npu-smi 已安装（可用 npu-smi info 查看设备状态）"
else
  say "  [WARN] npu-smi 未找到，可能不在 NPU 机器上（只做编译可以忽略）"
fi

# ---------------------------------------------------------------------------
# 4) 算子包安装情况（atc 生成单算子 om 的前置条件）
# ---------------------------------------------------------------------------
if [ -d "${ASCEND_HOME_PATH}/opp/vendors/add_custom" ]; then
  ok "已安装 add_custom 算子包"
else
  say "  [WARN] 未检测到已安装的 add_custom 算子包，执行 bash build.sh --install 后再跑 atc"
fi

# ---------------------------------------------------------------------------
# 5) 输出
# ---------------------------------------------------------------------------
if [ "${PRINT_ENV}" -eq 1 ]; then
  echo "ASCEND_HOME_PATH=${ASCEND_HOME_PATH}"
  echo "PKG_DIR=${PKG_DIR}"
  echo "ACL_INC_DIR=${ACL_INC_DIR}"
  echo "ACL_LIB_DIR=${ACL_LIB_DIR}"
  exit 0
fi

echo ""
if [ "${FAIL}" -ne 0 ]; then
  echo "环境检查未通过，请先补齐上面标记为 [MISS] 的项。" >&2
  exit 1
fi
echo "环境检查通过。"
