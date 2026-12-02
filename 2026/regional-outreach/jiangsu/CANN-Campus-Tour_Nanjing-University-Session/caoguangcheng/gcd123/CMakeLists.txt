cmake_minimum_required(VERSION 3.12.0)
project(gcd123)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ----------------------------------------------------------------------
# CANN 开发包路径：优先取环境变量 ASCEND_HOME_PATH
# ----------------------------------------------------------------------
if("$ENV{ASCEND_HOME_PATH}" STREQUAL "")
    set(ASCEND_HOME_PATH "/usr/local/Ascend/ascend-toolkit/latest")
else()
    set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}")
endif()
message(STATUS "ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}")

# SoC 型号，可通过环境变量 SOC_VERSION 覆盖，例如 Ascend910B4 / Ascend310P3
if("$ENV{SOC_VERSION}" STREQUAL "")
    set(SOC_VERSION "Ascend910B4")
else()
    set(SOC_VERSION "$ENV{SOC_VERSION}")
endif()
message(STATUS "SOC_VERSION = ${SOC_VERSION}")

include_directories(
    ${ASCEND_HOME_PATH}/include
    ${ASCEND_HOME_PATH}/include/profiling
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
)

link_directories(
    ${ASCEND_HOME_PATH}/lib64
    ${ASCEND_HOME_PATH}/lib
)

# ----------------------------------------------------------------------
# Host 侧：op_host/*.cpp 编译为算子 Host 动态库
# ----------------------------------------------------------------------
file(GLOB HOST_SRCS ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)

add_library(gcd123_host SHARED ${HOST_SRCS})
target_include_directories(gcd123_host PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
)
target_link_libraries(gcd123_host PRIVATE
    ascend_hal_stub
    c_sec
    dl
    rt
)

# ----------------------------------------------------------------------
# Kernel 侧：使用 ccec 交叉编译 AI Core 代码为 gcd123.o
# ----------------------------------------------------------------------
find_program(CCEC_EXEC ccec
    HINTS
    ${ASCEND_HOME_PATH}/compiler/ccec_compiler/bin
    ${ASCEND_HOME_PATH}/compiler/bin
)
if(NOT CCEC_EXEC)
    message(FATAL_ERROR "ccec not found under ${ASCEND_HOME_PATH}, please check CANN toolkit installation.")
endif()

set(KERNEL_OUT_DIR ${CMAKE_CURRENT_BINARY_DIR})
set(KERNEL_OBJ ${KERNEL_OUT_DIR}/gcd123.o)

file(GLOB KERNEL_SRCS ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)

add_custom_command(OUTPUT ${KERNEL_OBJ}
    COMMAND ${CCEC_EXEC}
            --backend=aicore
            --march=dav-c220
            --soc-version=${SOC_VERSION}
            -O2
            -I${ASCEND_HOME_PATH}/include
            -I${CMAKE_CURRENT_SOURCE_DIR}/op_host
            -o ${KERNEL_OBJ}
            ${KERNEL_SRCS}
    DEPENDS ${KERNEL_SRCS}
    COMMENT "Compiling kernel gcd123.cpp with ccec (soc=${SOC_VERSION})"
    VERBATIM
)

add_custom_target(gcd123_kernel ALL DEPENDS ${KERNEL_OBJ})

# ----------------------------------------------------------------------
# 汇总产物到 build/dist 目录
# ----------------------------------------------------------------------
add_custom_target(dist ALL
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/dist
    COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:gcd123_host> ${CMAKE_CURRENT_BINARY_DIR}/dist/
    COMMAND ${CMAKE_COMMAND} -E copy ${KERNEL_OBJ} ${CMAKE_CURRENT_BINARY_DIR}/dist/
    DEPENDS gcd123_host gcd123_kernel
    COMMENT "Collecting build artifacts into build/dist"
)
