cmake_minimum_required(VERSION 3.19.0)
project(AddCustom)

# 在加载ASC前配置构建目标。CACHE默认值允许用cmake -D或preset覆盖。
# 构建目标需与 op_host/add_custom.cpp 中 AddConfig 及 build.sh 中
# ASCEND_COMPUTE_UNIT 的值保持一致
if(NOT DEFINED ASCEND_COMPUTE_UNIT)
    set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING "AI processor series")
endif()
set(vendor_name "customize" CACHE STRING "Operator package vendor")

# 查找CANN软件包提供的ASC CMake modules
find_package(ASC REQUIRED)

npu_op_package(${vendor_name}
    TYPE RUN                           # 编译产物形态：RUN/STATIC/SHARED
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

add_subdirectory(op_host)
add_subdirectory(op_kernel)
