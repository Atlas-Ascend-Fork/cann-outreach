# =============================================================================
# Gcd123 算子构建配置（AscendC 自定义算子）
# - op_host：编译为 Host 侧算子库 libgcd123_ops.so（含算子注册与 Tiling）
# - op_kernel：通过 CANN 提供的 ascendc 编译能力交叉编译 AI Core Kernel
# =============================================================================
cmake_minimum_required(VERSION 3.16)
project(gcd123 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# --------------------------- CANN 包路径 ---------------------------
# 可通过 -DASCEND_CANN_PACKAGE_PATH 或环境变量 ASCEND_HOME_PATH 指定
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    if(DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}")
    else()
        set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    endif()
endif()
message(STATUS "ASCEND_CANN_PACKAGE_PATH = ${ASCEND_CANN_PACKAGE_PATH}")

if(NOT EXISTS "${ASCEND_CANN_PACKAGE_PATH}")
    message(FATAL_ERROR
        "未找到 CANN 包路径 ${ASCEND_CANN_PACKAGE_PATH}，"
        "请通过 -DASCEND_CANN_PACKAGE_PATH 或环境变量 ASCEND_HOME_PATH 指定。")
endif()

# 兼容不同 CANN 包布局（顶层 include/lib64 或架构子目录）
set(GCD123_INCLUDE_DIRS
    "${ASCEND_CANN_PACKAGE_PATH}/include"
    "${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/include"
    "${ASCEND_CANN_PACKAGE_PATH}/x86_64-linux/include")
set(GCD123_LIB_HINTS
    "${ASCEND_CANN_PACKAGE_PATH}/lib64"
    "${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/lib64"
    "${ASCEND_CANN_PACKAGE_PATH}/x86_64-linux/lib64")

# --------------------------- Host 侧 ---------------------------
file(GLOB OP_HOST_SRC "${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp")

add_library(gcd123_ops SHARED ${OP_HOST_SRC})

target_include_directories(gcd123_ops PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/op_host"
    ${GCD123_INCLUDE_DIRS})

foreach(_lib graph register runtime ascendcl)
    find_library(GCD123_${_lib}_LIB NAMES ${_lib} HINTS ${GCD123_LIB_HINTS})
    if(GCD123_${_lib}_LIB)
        target_link_libraries(gcd123_ops PRIVATE ${GCD123_${_lib}_LIB})
    endif()
endforeach()

# --------------------------- Kernel 侧 ---------------------------
file(GLOB OP_KERNEL_SRC "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp")

list(APPEND CMAKE_MODULE_PATH
    "${ASCEND_CANN_PACKAGE_PATH}/compiler/cmake"
    "${ASCEND_CANN_PACKAGE_PATH}/ascendc/cmake")

if(COMMAND ascendc_library)
    # ascendc_library 为 CANN 提供的 Kernel 交叉编译函数（ascend910b 等）
    ascendc_library(gcd123_kernels STATIC ${OP_KERNEL_SRC})
    target_include_directories(gcd123_kernels PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/op_host"
        ${GCD123_INCLUDE_DIRS})
else()
    message(WARNING
        "未检测到 ascendc_library（CANN cmake 模块），Kernel 交由算子加载/编译框架处理；"
        "Host 侧算子库 gcd123_ops 已正常构建。")
endif()
