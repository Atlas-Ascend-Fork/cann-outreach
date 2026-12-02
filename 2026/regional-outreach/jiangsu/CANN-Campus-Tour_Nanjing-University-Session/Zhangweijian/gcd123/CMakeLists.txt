cmake_minimum_required(VERSION 3.19.0)
project(gcd123)

# 在加载ASC前配置构建目标。CACHE默认值允许用cmake -D或preset覆盖。
if(NOT DEFINED ASCEND_COMPUTE_UNIT)
    set(ASCEND_SOC_SERIES "ascend910b1" CACHE STRING "AI processor series")  # 按实际SoC型号修改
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
