# =============================================================================
# add_custom 算子工程 - 顶层 CMakeLists.txt
#
# 声明算子包、加载 CANN 提供的 ASC CMake modules（npu_op_* 系列接口），
# 并添加 op_host / op_kernel 子目录进行编译。
# =============================================================================
cmake_minimum_required(VERSION 3.19.0)
project(add_custom)

# 构建目标：AI 处理器系列。
# 可在命令行用 -DASCEND_SOC_SERIES=<目标> 覆盖（如 Ascend910B / Ascend310B），
# 必须与 op_host/add_custom.cpp 中 AddConfig 保持一致。
if(NOT DEFINED ASCEND_COMPUTE_UNIT)
    set(ASCEND_SOC_SERIES "Ascend910B" CACHE STRING "AI processor series")
endif()

# 算子包 vendor 命名空间，用于区分不同厂商的算子包。
set(vendor_name "customize" CACHE STRING "Operator package vendor")
set(package_name ${vendor_name})

# 查找 CANN 软件包提供的 ASC CMake modules（npu_op_* 接口）。
find_package(ASC REQUIRED)

# 声明算子包并设置编译产物形态。
#   TYPE RUN : 生成 run 包，用于算子部署。
npu_op_package(${package_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

# 添加 Host 侧与 Kernel 侧子目录进行编译。
add_subdirectory(op_host)
add_subdirectory(op_kernel)
