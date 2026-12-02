cmake_minimum_required(VERSION 3.19.0)
project(Gcd123)

# 在加载 ASC 前配置构建目标。默认值可由 cmake -D 或 build.sh 覆盖。
# ascend910b 对应 Atlas A2 系列产品，请按实际产品形态修改。
if(NOT DEFINED ASCEND_COMPUTE_UNIT)
    set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING "AI processor series")
endif()
set(vendor_name "customize" CACHE STRING "Operator package vendor")

# 查找 CANN 软件包提供的 ASC CMake modules
find_package(ASC REQUIRED)

# 声明算子包：编译产物形态 RUN/STATIC/SHARED
npu_op_package(${vendor_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

add_subdirectory(op_host)
add_subdirectory(op_kernel)
