# =============================================================================
# CMakeLists.txt —— add_custom 自定义算子构建配置
#
# 构建两部分产物：
#   1. Kernel 侧：add_custom_kernel.cpp -> add_custom_kernel.o（Ascend C 内核）
#      使用 bisheng 编译器（昇腾 aicore 目标）交叉编译；
#   2. Host 侧：add_custom_tiling.cpp -> libadd_custom_tiling.so（tiling 动态库）
#      使用 g++ 编译，链接 CANN tiling 库。
#
# 说明：
#   - 依赖 CANN 环境变量 ASCEND_HOME_PATH（set_env.sh 中导出）；
#   - bisheng 编译器路径优先取环境变量 CANN_PACKAGE_DIR 下的
#     tools/bisheng/bin/bisheng，找不到时报错提示；
#   - 本文件只做编译配置，最终算子打包（.opkg / op 目录布局）由 build.sh
#     在 cmake 构建之后完成。
# =============================================================================
cmake_minimum_required(VERSION 3.16)
project(add_custom LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# -----------------------------------------------------------------------------
# 1. 定位 CANN 安装目录与工具链
# -----------------------------------------------------------------------------
if(DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
endif()
if(NOT DEFINED ASCEND_HOME_PATH OR NOT EXISTS "${ASCEND_HOME_PATH}")
    message(FATAL_ERROR
        "未找到 ASCEND_HOME_PATH（CANN 安装目录）。\n"
        "请先执行: source <ascend-toolkit>/set_env.sh")
endif()
message(STATUS "ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}")

# 内核交叉编译器：bisheng（Ascend C aicore 目标）
if(DEFINED ENV{CANN_PACKAGE_DIR})
    set(CANN_PACKAGE_DIR $ENV{CANN_PACKAGE_DIR})
endif()
find_program(BISHENG_COMPILER
    NAMES bisheng bisheng_gcc
    HINTS
        ${CANN_PACKAGE_DIR}/tools/bisheng/bin
        ${ASCEND_HOME_PATH}/tools/compiler/bisheng/bin
    NO_DEFAULT_PATH
)
if(NOT BISHENG_COMPILER)
    message(FATAL_ERROR
        "未找到 bisheng 编译器（Ascend C 内核编译需要）。\n"
        "请确认 CANN 已完整安装，或设置 CANN_PACKAGE_DIR 指向 tools/bisheng 所在包目录。")
endif()
message(STATUS "bisheng compiler = ${BISHENG_COMPILER}")

# -----------------------------------------------------------------------------
# 2. 公共头文件路径
#    - CANN include：tiling/platform/operator_list 等
#    - Ascend C 内核头文件（kernel_operator.h）：bisheng 工具链内置
# -----------------------------------------------------------------------------
set(CANN_INCLUDE_DIRS
    ${ASCEND_HOME_PATH}/include
    ${ASCEND_HOME_PATH}/include/acl
)
foreach(_dir IN LISTS CANN_INCLUDE_DIRS)
    if(NOT EXISTS "${_dir}")
        message(WARNING "CANN 头文件目录不存在: ${_dir}")
    endif()
endforeach()

# -----------------------------------------------------------------------------
# 3. Kernel 侧：add_custom_kernel.o（Ascend C 交叉编译目标）
# -----------------------------------------------------------------------------
set(KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/add_custom_kernel.cpp)
set(KERNEL_OUT ${CMAKE_CURRENT_BINARY_DIR}/kernel/add_custom_kernel.o)

file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/kernel)

add_custom_command(
    OUTPUT ${KERNEL_OUT}
    COMMAND ${BISHENG_COMPILER}
        -O2
        -std=c++17
        --aicore
        -I${CMAKE_CURRENT_SOURCE_DIR}/op_host
        -c ${KERNEL_SRC}
        -o ${KERNEL_OUT}
    DEPENDS ${KERNEL_SRC}
            ${CMAKE_CURRENT_SOURCE_DIR}/op_host/add_custom_tiling.h
    COMMENT "Compiling Ascend C kernel: add_custom_kernel.cpp -> add_custom_kernel.o"
    VERBATIM
)
add_custom_target(add_custom_kernel ALL DEPENDS ${KERNEL_OUT})

# -----------------------------------------------------------------------------
# 4. Host 侧：libadd_custom_tiling.so（tiling 动态库）
# -----------------------------------------------------------------------------
add_library(add_custom_tiling SHARED
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host/add_custom_tiling.cpp
)
target_include_directories(add_custom_tiling
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/op_host
        ${CANN_INCLUDE_DIRS}
)
target_link_directories(add_custom_tiling
    PUBLIC
        ${ASCEND_HOME_PATH}/lib64
)
target_link_libraries(add_custom_tiling
    PRIVATE
        tiling
        ascendcl
)
set_target_properties(add_custom_tiling PROPERTIES
    PREFIX "lib"
    OUTPUT_NAME "add_custom_tiling"
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/host
)

# -----------------------------------------------------------------------------
# 5. 构建信息汇总
# -----------------------------------------------------------------------------
message(STATUS "==========================================================")
message(STATUS "add_custom 构建配置完成：")
message(STATUS "  Kernel 产物: ${KERNEL_OUT}")
message(STATUS "  Host   产物: ${CMAKE_CURRENT_BINARY_DIR}/host/libadd_custom_tiling.so")
message(STATUS "==========================================================")
