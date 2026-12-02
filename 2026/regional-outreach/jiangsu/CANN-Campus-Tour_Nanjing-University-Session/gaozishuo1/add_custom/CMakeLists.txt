# add_custom 算子工程顶层构建配置
cmake_minimum_required(VERSION 3.19.0)
project(add_custom)

# 构建目标（AI 处理器系列），可通过 cmake -DASCEND_SOC_SERIES=xxx 或 build.sh 覆盖。
# 请将 ascendxxx 替换为实际型号（如 ascend910b3），并与 op_host/add_custom.cpp 中
# AICore().AddConfig("ascendxxx") 保持一致。
if(NOT DEFINED ASCEND_COMPUTE_UNIT)
    set(ASCEND_SOC_SERIES "ascendxxx" CACHE STRING "AI processor series")
endif()
set(vendor_name "customize" CACHE STRING "Operator package vendor")

# 查找 CANN 软件包提供的 ASC CMake modules
find_package(ASC REQUIRED)

# 声明算子包编译产物形态（RUN 包）
npu_op_package(${vendor_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

add_subdirectory(op_host)
add_subdirectory(op_kernel)
