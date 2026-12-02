cmake_minimum_required(VERSION 3.19.0)
project(Gcd123)

# 在加载ASC前配置构建目标。CACHE默认值允许用cmake -D或preset覆盖。
# 请修改 ASCEND_SOC_SERIES 为实际AI处理器系列（如 ascend910b / ascend910_93 / ascend310b），
# 需与 op_host/gcd123.cpp 中 AddConfig 保持一致。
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
