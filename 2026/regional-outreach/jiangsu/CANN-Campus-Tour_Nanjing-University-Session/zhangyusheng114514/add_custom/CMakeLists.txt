# ---------------------------------------------------------------------------
# add_custom 构建配置（Ascend C Kernel Launch 直调工程）
#
# 依赖：
#   - CANN Toolkit，提供 ascendc.cmake、Ascend C 编译器和 AscendCL
#   - CMake >= 3.16
#
# 主要产物：
#   build/add_custom         Host 侧可执行程序
#   build/libadd_custom_kernel.so  Ascend C Kernel 库
# ---------------------------------------------------------------------------
cmake_minimum_required(VERSION 3.16)
project(add_custom LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

# ---------------------------------------------------------------------------
# 定位 CANN 安装目录，优先级：
#   1. -DASCEND_CANN_PACKAGE_PATH=...
#   2. 环境变量 ASCEND_CANN_PACKAGE_PATH
#   3. 环境变量 ASCEND_HOME_PATH
#   4. 默认安装路径
# ---------------------------------------------------------------------------
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH OR "${ASCEND_CANN_PACKAGE_PATH}" STREQUAL "")
    if(DEFINED ENV{ASCEND_CANN_PACKAGE_PATH} AND NOT "$ENV{ASCEND_CANN_PACKAGE_PATH}" STREQUAL "")
        set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_CANN_PACKAGE_PATH}")
    elseif(DEFINED ENV{ASCEND_HOME_PATH} AND NOT "$ENV{ASCEND_HOME_PATH}" STREQUAL "")
        set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}")
    else()
        set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    endif()
endif()
set(ASCEND_CANN_PACKAGE_PATH "${ASCEND_CANN_PACKAGE_PATH}" CACHE PATH
    "CANN Toolkit installation directory")

if(NOT EXISTS "${ASCEND_CANN_PACKAGE_PATH}")
    message(FATAL_ERROR
        "CANN Toolkit not found at '${ASCEND_CANN_PACKAGE_PATH}'. "
        "Source the CANN environment first, or pass "
        "-DASCEND_CANN_PACKAGE_PATH=/path/to/ascend-toolkit/latest.")
endif()

set(SOC_VERSION "Ascend910B1" CACHE STRING
    "Target Ascend SoC, for example Ascend910B1 or Ascend310P3")

# ---------------------------------------------------------------------------
# 查找官方 ascendc.cmake。不同 CANN 版本的目录布局不一致，依次探测。
# ---------------------------------------------------------------------------
set(ASCENDC_CMAKE_FILE "")
foreach(candidate
        "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake"
        "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernels/interface/ascendc.cmake"
        "${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake"
        "${ASCEND_CANN_PACKAGE_PATH}/compiler/ascendc_kernel_cmake/ascendc.cmake"
        "${ASCEND_CANN_PACKAGE_PATH}/ascendc_kernel_cmake/ascendc.cmake")
    if(EXISTS "${candidate}")
        set(ASCENDC_CMAKE_FILE "${candidate}")
        break()
    endif()
endforeach()

if(ASCENDC_CMAKE_FILE STREQUAL "")
    message(FATAL_ERROR
        "Cannot find ascendc.cmake under '${ASCEND_CANN_PACKAGE_PATH}'. "
        "Check that the CANN Toolkit includes the Ascend C kernel build support.")
endif()
message(STATUS "ascendc.cmake: ${ASCENDC_CMAKE_FILE}")
message(STATUS "SOC_VERSION: ${SOC_VERSION}")
include("${ASCENDC_CMAKE_FILE}")

# 部分 CANN 版本的 ascendc_library 默认生成 STATIC 库；Kernel Launch 直调
# 通常使用 SHARED。若链接时报 aclrtlaunch_add_custom 未定义，可改为 STATIC。
set(ADD_CUSTOM_KERNEL_LIB_TYPE "SHARED" CACHE STRING
    "Library type for the Ascend C kernel (SHARED or STATIC)")

# ---------------------------------------------------------------------------
# 1. Kernel 库：编译 op_kernel/add_custom.cpp 并生成
#    aclrtlaunch_add_custom.h（位于构建目录）。
# ---------------------------------------------------------------------------
ascendc_library(add_custom_kernel ${ADD_CUSTOM_KERNEL_LIB_TYPE}
    "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/add_custom.cpp")

if(COMMAND ascendc_include_directories)
    ascendc_include_directories(add_custom_kernel PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/op_host")
else()
    target_include_directories(add_custom_kernel PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/op_host")
endif()

# ---------------------------------------------------------------------------
# 2. Host 可执行程序：读取数据、计算 Tiling、启动 Kernel、写回结果。
# ---------------------------------------------------------------------------
add_executable(add_custom
    "${CMAKE_CURRENT_SOURCE_DIR}/op_host/add_custom.cpp")

target_include_directories(add_custom PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/op_host"
    "${CMAKE_CURRENT_BINARY_DIR}"
    "${CMAKE_CURRENT_BINARY_DIR}/op_kernel"
    "${ASCEND_CANN_PACKAGE_PATH}/include"
    "${ASCEND_CANN_PACKAGE_PATH}/runtime/include"
    "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/tikcfw")

find_library(ASCENDCL_LIBRARY
    NAMES ascendcl
    PATHS
        "${ASCEND_CANN_PACKAGE_PATH}/lib64"
        "${ASCEND_CANN_PACKAGE_PATH}/runtime/lib64"
        "${ASCEND_CANN_PACKAGE_PATH}/lib64/stub"
        "${ASCEND_CANN_PACKAGE_PATH}/runtime/lib64/stub"
        "${ASCEND_CANN_PACKAGE_PATH}/lib"
    NO_DEFAULT_PATH)

if(NOT ASCENDCL_LIBRARY)
    find_library(ASCENDCL_LIBRARY NAMES ascendcl)
endif()

if(NOT ASCENDCL_LIBRARY)
    message(FATAL_ERROR "Cannot find libascendcl under '${ASCEND_CANN_PACKAGE_PATH}'.")
endif()

target_link_libraries(add_custom PRIVATE
    add_custom_kernel
    "${ASCENDCL_LIBRARY}")

get_filename_component(ASCENDCL_LIB_DIR "${ASCENDCL_LIBRARY}" DIRECTORY)
set_target_properties(add_custom PROPERTIES
    BUILD_RPATH "${ASCENDCL_LIB_DIR}"
    INSTALL_RPATH "${ASCENDCL_LIB_DIR}")

install(TARGETS add_custom RUNTIME DESTINATION bin)

message(STATUS "add_custom will be built at: ${CMAKE_BINARY_DIR}/add_custom")
