cmake_minimum_required(VERSION 3.19.0)
project(add_custom)

# 在加载 ASC 前配置构建目标。可通过 cmake -DASCEND_SOC_SERIES=xxx 覆盖。
if(NOT DEFINED ASCEND_SOC_SERIES)
    set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING "AI processor series")
endif()
set(vendor_name "customize" CACHE STRING "Operator package vendor")

# 查找 CANN 软件包提供的 ASC CMake modules
find_package(ASC REQUIRED)

# 编译产物形态：RUN/STATIC/SHARED
npu_op_package(${vendor_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

add_subdirectory(op_host)
add_subdirectory(op_kernel)
