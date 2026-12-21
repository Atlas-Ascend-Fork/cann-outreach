cmake_minimum_required(VERSION 3.19.0)
project(add_custom)

# 在加载 ASC 前配置构建目标。CACHE 默认值允许用 cmake -D 或 build.sh 覆盖。
if(NOT DEFINED ASCEND_COMPUTE_UNIT)
    set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING "AI processor series")
endif()
set(vendor_name "customize" CACHE STRING "Operator package vendor")

# 查找 CANN 软件包提供的 ASC CMake modules（提供 npu_op_* 系列接口）
find_package(ASC REQUIRED)

# 声明算子包：编译产物为 RUN 形态的算子安装包
npu_op_package(${vendor_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

add_subdirectory(op_host)
add_subdirectory(op_kernel)
