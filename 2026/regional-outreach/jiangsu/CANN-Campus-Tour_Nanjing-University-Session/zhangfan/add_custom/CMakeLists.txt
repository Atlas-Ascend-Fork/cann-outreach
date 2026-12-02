cmake_minimum_required(VERSION 3.16)
project(add_custom)
set(CMAKE_CXX_STANDARD 17)

if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest"
        CACHE STRING "CANN toolkit install path")
endif()

# device 侧核函数：使用 CANN 提供的 ascendc_library 构建
if(EXISTS ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake.cmake)
    include(${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake.cmake)
    ascendc_library(ascendc_kernels_npu STATIC op_kernel/add_custom.cpp)
else()
    # CPU 调试模式：无交叉工具链时按 aic 选项编译
    add_library(ascendc_kernels_cpu STATIC op_kernel/add_custom.cpp)
    target_compile_options(ascendc_kernels_cpu PRIVATE
        -mcpu=aiccore -mllvm -tai-pt-buffer-num=8)
endif()

# host 侧 tiling/注册代码（部署到框架时由算子库加载，这里一并编译校验语法）
add_library(op_host_obj OBJECT op_host/add_custom.cpp op_host/add_custom_tiling.cpp)
target_include_directories(op_host_obj PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/runtime/include)
