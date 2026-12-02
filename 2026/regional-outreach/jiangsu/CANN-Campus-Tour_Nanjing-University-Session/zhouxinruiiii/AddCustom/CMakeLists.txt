cmake_minimum_required(VERSION 3.19.0)
project(AddCustom)

# ---------------------------------------------------------------------------
# 配置构建目标（必须在 find_package(ASC) 之前设置）。
#
# ⚠️ 重要：下面的 "ascendxxx" 是占位符，请务必替换为你实际的 AI 处理器系列，
#    且必须与 op_host/add_custom.cpp 中 AICore().AddConfig("...") 的值保持一致。
#    常见取值示例：Ascend910B / Ascend910_93 / Ascend310P / Atlas A2 等，
#    以你所安装的 CANN 版本支持的产品形态为准。
#
# CACHE 默认值允许用 cmake -DASCEND_SOC_SERIES=... 或 preset 覆盖。
# ---------------------------------------------------------------------------
if(NOT DEFINED ASCEND_COMPUTE_UNIT)
    set(ASCEND_SOC_SERIES "ascendxxx" CACHE STRING "AI processor series")
endif()
set(vendor_name "customize" CACHE STRING "Operator package vendor")

# 查找 CANN 软件包提供的 ASC CMake modules
find_package(ASC REQUIRED)

npu_op_package(${vendor_name}
    TYPE RUN                           # 编译产物形态：RUN/STATIC/SHARED
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

add_subdirectory(op_host)
add_subdirectory(op_kernel)
