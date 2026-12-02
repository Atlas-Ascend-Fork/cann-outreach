# =============================================================================
# add_custom 算子构建配置（Kernel 直调 / KernelLaunch 模式）
#
# 目标：
#   1. 用 ascendc.cmake 提供的 ascendc_library() 把 op_kernel/add_custom.cpp
#      编译为目标 SoC 的 Ascend C Kernel 静态库；
#   2. 用普通 Host 编译器编译 op_host/ 下的驱动与 tiling，并链接上述 Kernel 库
#      与 AscendCL，产出可执行文件 add_custom_main。
#
# 可配置变量（均可用 -D 覆盖）：
#   RUN_MODE                 cpu / sim / npu，默认 npu
#   SOC_VERSION              目标芯片，默认 Ascend910B1
#   ASCEND_CANN_PACKAGE_PATH CANN 安装路径，默认 /usr/local/Ascend/ascend-toolkit/latest
#
# 典型用法见 build.sh 或 README.md。
# =============================================================================

cmake_minimum_required(VERSION 3.16)
project(add_custom CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type: Release / Debug" FORCE)
endif()

# ---------------------------------------------------------------- build options
set(RUN_MODE "npu" CACHE STRING "run mode: cpu (CPU debug) / sim (simulator) / npu")
set(SOC_VERSION "Ascend910B1" CACHE STRING "target SoC, e.g. Ascend310P3 / Ascend910B1 / Ascend910B4")
set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest" CACHE STRING "CANN install path")

# ---------------------------------------------------------------- CANN toolkit
if(DEFINED ENV{ASCEND_HOME_PATH} AND NOT "$ENV{ASCEND_HOME_PATH}" STREQUAL "")
    set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}")
else()
    set(ASCEND_HOME_PATH "${ASCEND_CANN_PACKAGE_PATH}")
endif()

set(ASCENDC_CMAKE_DIR "${ASCEND_HOME_PATH}/compiler/tikcpp/ascendc_kernel_cmake")
if(NOT EXISTS "${ASCENDC_CMAKE_DIR}/ascendc.cmake")
    message(FATAL_ERROR
        "未找到 ${ASCENDC_CMAKE_DIR}/ascendc.cmake。\n"
        "请先执行 source \${ASCEND_HOME_PATH}/set_env.sh，或通过 "
        "-DASCEND_CANN_PACKAGE_PATH=<CANN 安装路径> 指定。")
endif()

include("${ASCENDC_CMAKE_DIR}/ascendc.cmake")

message(STATUS "RUN_MODE         = ${RUN_MODE}")
message(STATUS "SOC_VERSION      = ${SOC_VERSION}")
message(STATUS "ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}")

# ---------------------------------------------------------------- kernel library
file(GLOB KERNEL_FILES "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp")
if(NOT KERNEL_FILES)
    message(FATAL_ERROR "op_kernel/ 下未找到 Kernel 源文件")
endif()

ascendc_library(ascendc_kernels_${RUN_MODE} STATIC ${KERNEL_FILES})

# Kernel 侧需要包含 op_host/add_custom_tiling.h（Host / Kernel 共用同一 Tiling 定义）
if(COMMAND ascendc_include_directories)
    ascendc_include_directories(ascendc_kernels_${RUN_MODE} PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/op_host")
endif()

if("${RUN_MODE}" STREQUAL "cpu")
    if(COMMAND ascendc_compile_definitions)
        ascendc_compile_definitions(ascendc_kernels_cpu PRIVATE -DASCENDC_CPU_DEBUG)
    endif()
endif()

# ---------------------------------------------------------------- host executable
add_executable(add_custom_main
    "${CMAKE_CURRENT_SOURCE_DIR}/op_host/main.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/op_host/add_custom_tiling.cpp")

target_include_directories(add_custom_main PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/op_host"
    "${CMAKE_CURRENT_BINARY_DIR}")

if("${RUN_MODE}" STREQUAL "cpu")
    # CPU 仿真：核函数通过 ICPU_RUN_KF 直接调用
    target_compile_definitions(add_custom_main PRIVATE ASCENDC_CPU_DEBUG)
endif()

target_link_libraries(add_custom_main PRIVATE
    ascendc_kernels_${RUN_MODE}
    ascendcl
    tiling_api
    register
    platform
    graph_base
    dl
    m)

# 可执行文件直接产出到构建目录根部，方便 build.sh 定位
set_target_properties(add_custom_main PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
