#!/usr/bin/env bash
# =============================================================================
# 环境自检脚本: 检查 CANN 工具包、设备与构建依赖
#
# 用法: bash scripts/check_env.sh
# 返回码: 0 = 全部通过; 1 = 存在未通过项
# =============================================================================
set -u

fail=0
pass() { echo "[OK]   $1"; }
failmsg() { echo "[FAIL] $1"; fail=1; }

# ---------- 1. CANN 工具包 ----------
if [[ -n "${ASCEND_HOME_PATH:-}" && -d "${ASCEND_HOME_PATH}" ]]; then
    pass "ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}"
    if [[ -d "${ASCEND_HOME_PATH}/tools/cmake/cmake_modules" ]]; then
        pass "CANN CMake 模块 (tools/cmake/cmake_modules)"
    else
        failmsg "CANN CMake 模块缺失: ${ASCEND_HOME_PATH}/tools/cmake/cmake_modules"
    fi
    if [[ -d "${ASCEND_HOME_PATH}/include" ]]; then
        pass "CANN include 目录"
    else
        failmsg "CANN include 目录缺失: ${ASCEND_HOME_PATH}/include"
    fi
else
    failmsg "ASCEND_HOME_PATH 未设置或目录不存在 (CANN 工具包路径)"
fi

# ---------- 2. 构建依赖 ----------
if command -v cmake >/dev/null 2>&1; then
    cmake_ver="$(cmake --version | head -n1 | grep -oE '[0-9]+\.[0-9]+' | head -n1)"
    major="${cmake_ver%%.*}"
    minor="${cmake_ver#*.}"
    if [[ "${major}" -gt 3 || ( "${major}" -eq 3 && "${minor}" -ge 16 ) ]]; then
        pass "cmake ${cmake_ver} (>= 3.16)"
    else
        failmsg "cmake 版本过低: ${cmake_ver} (需要 >= 3.16)"
    fi
else
    failmsg "未找到 cmake"
fi
if command -v g++ >/dev/null 2>&1; then
    pass "g++ ($(g++ --version | head -n1 | awk '{print $3}'))"
else
    failmsg "未找到 g++"
fi

# ---------- 3. NPU 设备 ----------
if command -v npu-smi >/dev/null 2>&1; then
    if npu-smi info >/dev/null 2>&1; then
        pass "npu-smi (NPU 驱动/固件正常, 设备可见)"
    else
        failmsg "npu-smi info 执行失败 (驱动/固件未装好或无设备)"
    fi
else
    failmsg "未找到 npu-smi (驱动/固件未安装?)"
fi

echo
if [[ ${fail} -eq 0 ]]; then
    echo "环境检查通过, 可执行 ./build.sh 构建算子。"
else
    echo "环境检查存在未通过项, 请先处理上方 [FAIL] 项。"
fi
exit "${fail}"
