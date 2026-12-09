# gcd123 算子工程顶层 CMake 配置
cmake_minimum_required(VERSION 3.16)

project(gcd123 CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 查找 CANN 编译库（依赖预设变量 ASCEND_CANN_PACKAGE_PATH）
find_package(ASCEND REQUIRED)

set(package_name ${vendor_name})

# 定义算子安装包形态（RUN 包）
npu_op_package(${package_name}
    TYPE RUN
    CONFIG
        ENABLE_SOURCE_PACKAGE ${ENABLE_SOURCE_PACKAGE}
        ENABLE_BINARY_PACKAGE ${ENABLE_BINARY_PACKAGE}
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

add_subdirectory(op_host)
add_subdirectory(op_kernel)

npu_op_package_add(${package_name}
    LIBRARY ascendc_kernels
)
npu_op_package_add(${package_name}
    LIBRARY
        cust_optiling
        cust_opapi
        cust_op_proto
)
