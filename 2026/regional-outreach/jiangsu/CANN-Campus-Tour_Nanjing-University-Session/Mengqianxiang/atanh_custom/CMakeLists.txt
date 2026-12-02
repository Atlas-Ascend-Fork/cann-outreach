cmake_minimum_required(VERSION 3.16.0)
project(atanh)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CANN 包路径，可按实际环境修改：
# cmake -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest ..
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()

# CANN 自带的 AscendC CMake 宏：负责用毕昇编译器编译核函数
include(${ASCEND_CANN_PACKAGE_PATH}/cmake/ascendc.cmake)

# 设备侧核函数编译为库
ascendc_library(atanh_kernel SHARED
    op_kernel/atanh.cpp
)

# host 侧：shape/类型推理 + tiling + 算子注册
file(GLOB OP_HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)
add_library(atanh SHARED ${OP_HOST_SRC})
target_include_directories(atanh PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
)
target_link_libraries(atanh PRIVATE
    ascendcl
    atanh_kernel
)
