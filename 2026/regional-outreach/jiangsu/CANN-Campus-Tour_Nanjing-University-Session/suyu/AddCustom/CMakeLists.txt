cmake_minimum_required(VERSION 3.19.0)
project(AddCustom)

# ── 构建目标配置 ────────────────────────────────────────────────────────────
# ASCEND_SOC_SERIES 选择构建目标（AI 处理器系列），须与 op_host/add_custom.cpp
# 中的 AddConfig 保持一致。多目标时配置多个取值，且 Host 原型需对每个目标分别 AddConfig。
# 也可用 cmake -DASCEND_SOC_SERIES=ascend310b 覆盖。
if(NOT DEFINED ASCEND_COMPUTE_UNIT)
    set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING "AI processor series")
endif()
set(vendor_name "customize" CACHE STRING "Operator package vendor")

# 查找 CANN 软件包提供的 ASC CMake modules
# （需先 source /usr/local/Ascend/cann/set_env.sh 加载 CANN 环境）
find_package(ASC REQUIRED)

# 声明算子包
npu_op_package(${vendor_name}
    TYPE RUN                           # 编译产物形态：RUN/STATIC/SHARED
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

add_subdirectory(op_host)
add_subdirectory(op_kernel)
