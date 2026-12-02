#!/bin/bash
# =============================================================================
# check_env.sh —— Atanh 算子编译/验证环境检查脚本
#
# 功能：检查编译与验证 Atanh 算子所需的软件环境是否就绪，并打印版本信息。
# 用法：
#   bash scripts/check_env.sh
# 说明：脚本只做环境探测，不修改任何配置；退出码 0 表示关键项全部就绪。
# =============================================================================

set -u

PASS=0
FAIL=0

check() {
    # $1: 描述, $2: 0=OK / 1=FAIL
    if [ "$2" -eq 0 ]; then
        echo "  [OK]   $1"
        PASS=$((PASS + 1))
    else
        echo "  [FAIL] $1"
        FAIL=$((FAIL + 1))
    fi
}

echo "=============================================================="
echo " Atanh 算子环境检查"
echo "=============================================================="

# ---- 1. 操作系统与架构 -------------------------------------------------------
echo ""
echo "[1] 操作系统与架构"
OS_NAME=$(uname -s 2>/dev/null || echo "unknown")
OS_ARCH=$(uname -m 2>/dev/null || echo "unknown")
echo "  系统: ${OS_NAME}  架构: ${OS_ARCH}"
if [ "${OS_NAME}" = "Linux" ] && { [ "${OS_ARCH}" = "aarch64" ] || [ "${OS_ARCH}" = "x86_64" ]; }; then
    check "操作系统为 Linux (aarch64/x86_64)" 0
else
    check "操作系统为 Linux (aarch64/x86_64)" 1
fi

# ---- 2. CANN 软件包 ---------------------------------------------------------
echo ""
echo "[2] CANN 软件包"
CANN_HOME=""
if [ -n "${ASCEND_CANN_PACKAGE_PATH:-}" ] && [ -d "${ASCEND_CANN_PACKAGE_PATH}" ]; then
    CANN_HOME="${ASCEND_CANN_PACKAGE_PATH}"
elif [ -n "${ASCEND_HOME_PATH:-}" ] && [ -d "${ASCEND_HOME_PATH}" ]; then
    CANN_HOME="${ASCEND_HOME_PATH}"
elif [ -n "${ASCEND_TOOLKIT_HOME:-}" ] && [ -d "${ASCEND_TOOLKIT_HOME}" ]; then
    CANN_HOME="${ASCEND_TOOLKIT_HOME}"
elif [ -d "/usr/local/Ascend/ascend-toolkit/latest" ]; then
    CANN_HOME="/usr/local/Ascend/ascend-toolkit/latest"
fi

if [ -n "${CANN_HOME}" ]; then
    echo "  CANN 路径: ${CANN_HOME}"
    check "找到 CANN 软件包" 0
    if [ -x "${CANN_HOME}/compiler/ccec_compiler/bin/ccec_compiler" ]; then
        check "Ascend C 编译器 (ccec_compiler) 可用" 0
    else
        check "Ascend C 编译器 (ccec_compiler) 可用" 1
    fi
    if [ -d "${CANN_HOME}/ops/inc" ] && [ -d "${CANN_HOME}/ops/kernel/inc" ]; then
        check "Host / Kernel 头文件目录（ops/inc、ops/kernel/inc）可用" 0
    else
        check "Host / Kernel 头文件目录（ops/inc、ops/kernel/inc）可用" 1
    fi
    if command -v msopst >/dev/null 2>&1 || [ -x "${CANN_HOME}/python/site-packages/bin/msopst" ]; then
        check "msopst（ST 测试工具）可用" 0
    else
        check "msopst（ST 测试工具）可用（上板验证需要）" 1
    fi
else
    check "找到 CANN 软件包" 1
    echo "  提示: 请先执行 CANN 的 set_env 脚本，例如:"
    echo "        source /usr/local/Ascend/ascend-toolkit/set_env.sh"
fi

# ---- 3. NPU 设备 ------------------------------------------------------------
echo ""
echo "[3] NPU 设备"
if command -v npu-smi >/dev/null 2>&1; then
    npu-smi info 2>/dev/null | sed 's/^/  /' || echo "  npu-smi 执行异常"
    check "npu-smi 可用" 0
else
    check "npu-smi 可用（上板验证需要昇腾 NPU）" 1
fi

# ---- 4. 构建工具 ------------------------------------------------------------
echo ""
echo "[4] 构建工具"
for tool in cmake g++ make; do
    if command -v "${tool}" >/dev/null 2>&1; then
        ver=$("${tool}" --version 2>/dev/null | head -n 1)
        check "${tool} 可用（${ver}）" 0
    else
        check "${tool} 可用" 1
    fi
done

# ---- 5. Python 依赖 ---------------------------------------------------------
echo ""
echo "[5] Python 依赖"
if command -v python3 >/dev/null 2>&1; then
    check "python3 可用（$(python3 --version 2>&1)）" 0
    if python3 -c "import numpy" >/dev/null 2>&1; then
        check "numpy 可用（$(python3 -c 'import numpy; print(numpy.__version__)' 2>/dev/null)）" 0
    else
        check "numpy 可用（CPU 参考验证需要）" 1
    fi
else
    check "python3 可用" 1
fi

# ---- 汇总 -------------------------------------------------------------------
echo ""
echo "=============================================================="
echo " 检查完成: 通过 ${PASS} 项, 失败 ${FAIL} 项"
echo "=============================================================="
if [ "${FAIL}" -gt 0 ]; then
    echo " 存在未通过项，请根据上方 [FAIL] 提示修复后重试。"
    exit 1
fi
echo " 环境就绪，可执行 bash build.sh 编译算子。"
exit 0
