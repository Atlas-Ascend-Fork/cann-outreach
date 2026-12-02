cmake_minimum_required(VERSION 3.16)
project(gcd123)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CANN 环境根目录（可通过 -DASCEND_CANN_PACKAGE_PATH=xxx 覆盖）
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    if(DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_HOME_PATH})
    elseif(EXISTS "${HOME}/Ascend/ascend-toolkit/latest")
        set(ASCEND_CANN_PACKAGE_PATH "${HOME}/Ascend/ascend-toolkit/latest")
    else()
        set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    endif()
endif()

message(STATUS "ASCEND_CANN_PACKAGE_PATH = ${ASCEND_CANN_PACKAGE_PATH}")

# Host 侧算子库目标
add_library(gcd123_host SHARED
    op_host/gcd123.cpp
)

target_include_directories(gcd123_host PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
)

target_link_directories(gcd123_host PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/lib64
)

target_link_libraries(gcd123_host PRIVATE
    cce
    register
    graph
    ascendcl
    tiling_stub
)

# Kernel 侧：通过 AscendC 内置编译机制生成 NPU 二进制
# 使用 add_kernel 或 ascendc_library（按 CANN 版本提供的接口）
if(COMMAND ascendc_library)
    ascendc_library(gcd123_kernel SHARED
        op_kernel/gcd123.cpp
    )
elseif(COMMAND add_kernel)
    add_kernel(gcd123_kernel
        KERNEL_TYPE aicore
        SOURCES op_kernel/gcd123.cpp
    )
else()
    # 兼容不支持 ascendc_library 的旧版本：退化为普通静态库，
    # 由 op_host 构建流程统一打包
    add_library(gcd123_kernel STATIC
        op_kernel/gcd123.cpp
    )
    target_compile_options(gcd123_kernel PRIVATE
        --cce-aicore
        -mllvm -cce-aicore-number-core=1
    )
    target_include_directories(gcd123_kernel PRIVATE
        ${ASCEND_CANN_PACKAGE_PATH}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    )
endif()

# 安装：将产物放入 build_out 下的标准目录结构
install(TARGETS gcd123_host gcd123_kernel
        LIBRARY DESTINATION lib
        ARCHIVE DESTINATION lib)
