# add_custom 算子工程顶层 CMakeLists.txt
#
# 构建目标：ASCEND_SOC_SERIES，默认 ascend910b（Atlas A2 系列）。
# 其他芯片可通过配置期参数覆盖，例如：
#   cmake -S . -B build -DASCEND_SOC_SERIES=ascend910c
# 注意：切换芯片时需同步修改 op_host/add_custom.cpp 中的 AddConfig("...")。
cmake_minimum_required(VERSION 3.19.0)
project(AddCustom)

# 在加载 ASC 前配置构建目标。CACHE 默认值允许用 cmake -D 或 preset 覆盖。
if(NOT DEFINED ASCEND_COMPUTE_UNIT)
    set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING "AI processor series")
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
