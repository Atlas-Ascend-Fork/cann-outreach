# =============================================================================
# add_custom 算子工程 - 顶层 CMake 构建配置
#
# 构建产物 (位于 build/ 目录):
#   build/lib/libadd_custom.so            host 侧动态库 (opinfo + tiling)
#   build/bin/add_custom.so               kernel 侧动态库 (Ascend C)
#   build/op_proto/add_custom_proto.pb    算子原型
#   build/opkg/                           组装后的算子包 (bin + lib + op_proto)
#
# 用法 (由 build.sh 自动调用, 也可手动执行):
#   cmake .. -DASCEND_HOME_PATH=<CANN工具包路径>
#   make -j
# =============================================================================

cmake_minimum_required(VERSION 3.13)
project(add_custom CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# -----------------------------------------------------------------------------
# 1. CANN 工具包路径: 优先 -DASCEND_HOME_PATH=xxx, 其次环境变量 ASCEND_HOME_PATH
# -----------------------------------------------------------------------------
if(NOT DEFINED ASCEND_HOME_PATH)
    if(DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
    endif()
endif()

if(NOT DEFINED ASCEND_HOME_PATH OR "${ASCEND_HOME_PATH}" STREQUAL "")
    message(FATAL_ERROR
        "未找到 CANN 工具包路径。请设置环境变量 ASCEND_HOME_PATH, "
        "或通过 -DASCEND_HOME_PATH=<path> 传入。")
endif()
message(STATUS "ASCEND_HOME_PATH: ${ASCEND_HOME_PATH}")

# 架构头文件路径 (可通过 -DARCH_PATH 覆盖, 例如不同芯片型号使用不同 include 目录)
if(NOT DEFINED ARCH_PATH)
    set(ARCH_PATH ${ASCEND_HOME_PATH}/include)
endif()

# -----------------------------------------------------------------------------
# 2. 输出目录
# -----------------------------------------------------------------------------
set(LIB_OUTPUT_PATH   ${CMAKE_BINARY_DIR}/lib)
set(BIN_OUTPUT_PATH   ${CMAKE_BINARY_DIR}/bin)
set(PROTO_OUTPUT_PATH ${CMAKE_BINARY_DIR}/op_proto)
file(MAKE_DIRECTORY ${LIB_OUTPUT_PATH})
file(MAKE_DIRECTORY ${BIN_OUTPUT_PATH})
file(MAKE_DIRECTORY ${PROTO_OUTPUT_PATH})

# -----------------------------------------------------------------------------
# 3. 全局编译配置
# -----------------------------------------------------------------------------
add_compile_options(
    -fPIC
    -fstack-protector-strong
    -D_FORTIFY_SOURCE=2
    -Wformat=2
    -Wformat-security
)

include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ASCEND_HOME_PATH}/include
    ${ARCH_PATH}
)

link_directories(
    ${ASCEND_HOME_PATH}/lib64
    ${ASCEND_HOME_PATH}/lib64/ascendc
)

# -----------------------------------------------------------------------------
# 4. host 侧动态库 (opinfo + tiling)
# -----------------------------------------------------------------------------
add_subdirectory(op_host)

# -----------------------------------------------------------------------------
# 5. kernel 侧动态库: 使用 bisheng 编译器编译 Ascend C 代码
# -----------------------------------------------------------------------------
set(BISHENG_COMPILER ${ASCEND_HOME_PATH}/tools/bisheng/bin/bisheng)
if(NOT EXISTS ${BISHENG_COMPILER})
    message(FATAL_ERROR
        "未找到 bisheng 编译器: ${BISHENG_COMPILER}, 请确认 CANN 工具包安装完整。")
endif()

set(KERNEL_SRC      ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/add_custom.cpp)
set(KERNEL_TILING_H ${CMAKE_CURRENT_SOURCE_DIR}/op_host/add_custom_tiling.h)
set(KERNEL_SO       ${BIN_OUTPUT_PATH}/add_custom.so)

add_custom_command(
    OUTPUT ${KERNEL_SO}
    COMMAND ${BISHENG_COMPILER}
            -shared
            -fPIC
            -O2
            -std=c++14
            -mcpu=da_8000
            -I${ASCEND_HOME_PATH}/include
            -I${CMAKE_CURRENT_SOURCE_DIR}/op_host
            -o ${KERNEL_SO}
            ${KERNEL_SRC}
    DEPENDS ${KERNEL_SRC} ${KERNEL_TILING_H}
    COMMENT "bisheng: compiling kernel add_custom.so"
    VERBATIM
)

add_custom_target(add_custom_kernel ALL DEPENDS ${KERNEL_SO})

# 算子原型由 scripts/gen_ops_info.py 生成于工程根目录 op_proto/, 编译期拷贝到输出目录
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/op_proto/add_custom_proto.pb)
    add_custom_command(
        TARGET add_custom_kernel
        POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy
                ${CMAKE_CURRENT_SOURCE_DIR}/op_proto/add_custom_proto.pb
                ${PROTO_OUTPUT_PATH}/
        COMMENT "copying op proto to ${PROTO_OUTPUT_PATH}"
    )
endif()
