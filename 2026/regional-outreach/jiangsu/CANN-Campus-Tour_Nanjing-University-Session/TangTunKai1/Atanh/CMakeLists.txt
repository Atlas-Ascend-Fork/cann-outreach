cmake_minimum_required(VERSION 3.19.0)
project(Atanh)

# 构建目标芯片：默认 ascend910b（Atlas A2 系列），可用 cmake -D 或 CMakePresets 覆盖
if(NOT DEFINED ASCEND_COMPUTE_UNIT)
    set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING "AI processor series")
endif()
set(vendor_name "customize" CACHE STRING "Operator package vendor")

# 查找 CANN 软件包提供的 ASC CMake modules（npu_op_* 系列接口）
find_package(ASC REQUIRED)

# 声明算子包，编译产物为 .run 格式的算子安装包
npu_op_package(${vendor_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

add_subdirectory(op_host)
add_subdirectory(op_kernel)
