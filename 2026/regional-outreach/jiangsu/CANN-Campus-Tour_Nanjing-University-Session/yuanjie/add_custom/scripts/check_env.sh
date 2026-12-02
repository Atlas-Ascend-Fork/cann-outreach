#!/usr/bin/env bash
# =============================================================================
# check_env.sh —— add_custom 算子开发/运行环境检查
#
# 用法：
#   bash scripts/check_env.sh
#
# 说明：
#   依次检查 CANN 安装路径、NPU 设备与驱动、Python 依赖、
#   编译器（bisheng / g++）。全部通过时以 0 退出，否则以 1 退出。
# =============================================================================
set -uo pipefail

PASS=0
FAIL=0

ok()   { echo "[OK]   $1"; PASS=$((PASS + 1)); }
bad()  { echo "[FAIL] $1"; FAIL=$((FAIL + 1)); }
info() { echo "[INFO] $1"; }

echo "========== add_custom 环境检查 =========="

# 1. CANN 安装路径 -----------------------------------------------------------
if [ -n "${ASCEND_HOME_PATH:-}" ] && [ -d "${ASCEND_HOME_PATH}" ]; then
    ok "ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}"
else
    bad "未设置或目录不存在 ASCEND_HOME_PATH（CANN 安装目录）"
    info "请先 source CANN 的 set_env.sh，例如："
    info "  source /usr/local/Ascend/ascend-toolkit/set_env.sh"
fi

if [ -n "${CANN_PACKAGE_DIR:-}" ]; then
    ok "CANN_PACKAGE_DIR = ${CANN_PACKAGE_DIR}"
else
    info "CANN_PACKAGE_DIR 未设置（可选，bisheng 编译器所在包目录）"
fi

# 2. NPU 设备与驱动 ----------------------------------------------------------
if command -v npu-smi >/dev/null 2>&1; then
    if npu-smi info -l >/dev/null 2>&1; then
        ok "检测到 NPU 设备：$(npu-smi info -l | head -n 1)"
    else
        bad "npu-smi 存在但无法枚举 NPU 设备（驱动/固件可能异常）"
    fi
else
    bad "未找到 npu-smi（未安装昇腾驱动或 PATH 未包含 ascend-toolkit/bin）"
fi

# 3. Python 依赖 -------------------------------------------------------------
if command -v python3 >/dev/null 2>&1; then
    if python3 -c "import numpy" >/dev/null 2>&1; then
        ok "python3 + numpy 可用"
    else
        bad "python3 存在但缺少 numpy（验证脚本依赖）"
    fi
    if python3 -c "import acl" >/dev/null 2>&1; then
        ok "acl（CANN Python 运行时）可导入"
    else
        bad "acl 不可导入（请先 source set_env.sh 并确认 CANN python 包已安装）"
    fi
else
    bad "未找到 python3"
fi

# 4. 编译器 ------------------------------------------------------------------
if command -v bisheng >/dev/null 2>&1; then
    ok "bisheng 编译器可用（Ascend C 内核编译）"
else
    bad "未找到 bisheng 编译器（Ascend C 内核编译需要，位于 CANN 工具链）"
fi

if command -v g++ >/dev/null 2>&1; then
    ok "g++ 可用（Host 侧 tiling 编译）：$(g++ --version | head -n 1)"
else
    bad "未找到 g++（Host 侧 tiling 编译需要）"
fi

# 5. 结果汇总 ----------------------------------------------------------------
echo "------------------------------------------"
echo "检查完成：通过 ${PASS} 项，失败 ${FAIL} 项"
echo "=========================================="
if [ "${FAIL}" -eq 0 ]; then
    echo "[RESULT] 环境就绪，可以执行 ./build.sh 编译算子。"
    exit 0
else
    echo "[RESULT] 环境未就绪，请按上述 [FAIL] 项处理后重试。"
    exit 1
fi
