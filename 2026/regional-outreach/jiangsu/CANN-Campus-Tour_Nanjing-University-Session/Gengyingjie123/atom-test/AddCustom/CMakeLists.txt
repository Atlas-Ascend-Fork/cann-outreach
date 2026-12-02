cmake_minimum_required(VERSION 3.19.0)
project(AddCustom)

# 在加载 ASC 之前配置构建目标；CACHE 默认值允许用 cmake -D 或 preset 覆盖，例如：
#   cmake -S . -B build -DASCEND_SOC_SERIES=Ascend910B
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
