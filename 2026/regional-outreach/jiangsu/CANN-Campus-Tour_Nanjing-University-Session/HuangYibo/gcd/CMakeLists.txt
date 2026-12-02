cmake_minimum_required(VERSION 3.16.0)

project(gcd123)

find_package(ASC REQUIRED)

# 构建目标：昇腾 910B（A2 系列）。可用 cmake -DASCEND_COMPUTE_UNIT=xxx 覆盖，
# 注意需与 op_host/gcd123.cpp 中的 AddConfig("ascend910b") 保持一致。
if(NOT DEFINED ASCEND_COMPUTE_UNIT)
    set(ASCEND_COMPUTE_UNIT ascend910b)
endif()

set(package_name custom)

npu_op_package(${package_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}
)

add_subdirectory(op_host)
add_subdirectory(op_kernel)
