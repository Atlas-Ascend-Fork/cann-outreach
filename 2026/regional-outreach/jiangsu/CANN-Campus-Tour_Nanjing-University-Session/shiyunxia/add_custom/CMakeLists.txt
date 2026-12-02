cmake_minimum_required(VERSION 3.16)
project(add_custom LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CANN Toolkit 路径
if(NOT DEFINED ASCEND_HOME_PATH)
    if(DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
    elseif(EXISTS /usr/local/Ascend/ascend-toolkit/latest)
        set(ASCEND_HOME_PATH /usr/local/Ascend/ascend-toolkit/latest)
    else()
        set(ASCEND_HOME_PATH $ENV{HOME}/Ascend/ascend-toolkit/latest)
    endif()
endif()
message(STATUS "ASCEND_HOME_PATH: ${ASCEND_HOME_PATH}")

if(NOT DEFINED BUILD_MODE)
    set(BUILD_MODE NPU)
endif()
message(STATUS "BUILD_MODE: ${BUILD_MODE}")

# 引入 CANN 提供的 Ascend C 编译模块
list(APPEND CMAKE_MODULE_PATH
     ${ASCEND_HOME_PATH}/compiler/cmake
     ${ASCEND_HOME_PATH}/tools/cmake
     ${CMAKE_CURRENT_SOURCE_DIR}/cmake)

# 收集源文件
file(GLOB_RECURSE KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)
file(GLOB_RECURSE HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)

# ---------------------------------------------------------------------------
# Kernel 侧：使用 ascendc_library 编译为算子 kernel
# ---------------------------------------------------------------------------
if(BUILD_MODE STREQUAL "NPU")
    # NPU 模式：Host 侧编译为 so，Kernel 侧由 CANN 提供的 ascendc 编译规则处理
    include(ascend)
    ascendc_library(add_custom_kernel STATIC ${KERNEL_SRC})

    add_library(add_custom_host SHARED ${HOST_SRC})
    target_include_directories(add_custom_host PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/op_host
        ${ASCEND_HOME_PATH}/include
        ${ASCEND_HOME_PATH}/include/experiment
        ${ASCEND_HOME_PATH}/include/experiment/register
        ${ASCEND_HOME_PATH}/include/graph
        ${ASCEND_HOME_PATH}/include/ge
        ${ASCEND_HOME_PATH}/include/tiling
        ${ASCEND_HOME_PATH}/include/tiling/graph)
    target_link_libraries(add_custom_host PRIVATE
        ascend_tiling prototype_common c_sec)
else()
    # CPU 模式：编译可在 x86 上运行的仿真可执行文件
    add_executable(add_custom_cpu ${KERNEL_SRC} ${HOST_SRC})
    target_include_directories(add_custom_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/op_host
        ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
        ${ASCEND_HOME_PATH}/include
        ${ASCEND_HOME_PATH}/include/experiment)
endif()
