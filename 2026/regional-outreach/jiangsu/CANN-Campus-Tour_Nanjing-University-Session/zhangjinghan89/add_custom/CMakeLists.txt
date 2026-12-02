# add_custom 自定义算子工程顶层构建配置
#
# 编译目标（SOC 系列）通过 ASCEND_SOC_SERIES 指定，例如：
#   cmake -S . -B build -DASCEND_SOC_SERIES=ascend910b1
# 注意：op_host/add_custom.cpp 中 AddConfig 的取值需与其保持一致。

cmake_minimum_required(VERSION 3.19.0)
project(AddCustom LANGUAGES CXX)

# 在加载 ASC 前配置构建目标；CACHE 默认值允许用 cmake -D 覆盖
if(NOT DEFINED ASCEND_COMPUTE_UNIT)
    set(ASCEND_SOC_SERIES "ascend910b1" CACHE STRING "AI processor series")
endif()
set(vendor_name "customize" CACHE STRING "Operator package vendor")

# 查找 CANN 软件包提供的 ASC CMake modules
find_package(ASC REQUIRED)

npu_op_package(${vendor_name}
    TYPE RUN                            # 编译产物形态：RUN / STATIC / SHARED
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

add_subdirectory(op_host)
add_subdirectory(op_kernel)
