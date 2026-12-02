# =============================================================================
#  gcd123（Gcd，最大公约数）自定义算子工程 —— CMake 构建配置
#
#  构建目标：
#    gcd123_op_host  Host 侧动态库：算子原型（self/other -> out）、InferShape、
#                    InferDataType、Tiling 的注册与实现
#    gcd123_kernel   Kernel 侧目标库：由 CANN 的 AscendC 编译框架按 SoC 架构编译
#    gcd123_package  产物收集目标：把 Host 侧动态库拷贝到 build_out/
#
#  依赖：CANN Toolkit（Ascend C 编译框架 + GE）
#        通过环境变量 ASCEND_HOME_PATH 定位（source <CANN>/bin/setenv.bash 后可用）
# =============================================================================
cmake_minimum_required(VERSION 3.16.0)

project(gcd123_custom_op LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release")
endif()

# -----------------------------------------------------------------------------
# 1. 工程级变量
# -----------------------------------------------------------------------------
set(GCD123_OP_NAME      "Gcd123")
set(GCD123_KERNEL_NAME  "gcd123")
set(GCD123_HOST_SRC     "${CMAKE_CURRENT_SOURCE_DIR}/op_host/gcd123.cpp")
set(GCD123_KERNEL_SRC   "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/gcd123.cpp")
set(GCD123_TILING_INC   "${CMAKE_CURRENT_SOURCE_DIR}/op_host")
set(GCD123_OUTPUT_DIR   "${CMAKE_CURRENT_SOURCE_DIR}/build_out")

set(GCD123_SOC_VERSION "ascend910b" CACHE STRING
    "目标 SoC 版本，本工程支持 ascend910b / ascend910_93")
# CANN 的 AscendC 编译框架依据 SOC_VERSION 选择目标架构
set(SOC_VERSION "${GCD123_SOC_VERSION}")

# -----------------------------------------------------------------------------
# 2. 定位 CANN 安装路径
# -----------------------------------------------------------------------------
if(DEFINED ENV{ASCEND_HOME_PATH} AND NOT "$ENV{ASCEND_HOME_PATH}" STREQUAL "")
    set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}")
elseif(DEFINED ENV{ASCEND_CANN_PACKAGE_PATH} AND NOT "$ENV{ASCEND_CANN_PACKAGE_PATH}" STREQUAL "")
    set(ASCEND_HOME_PATH "$ENV{ASCEND_CANN_PACKAGE_PATH}")
else()
    set(ASCEND_HOME_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()

if(NOT EXISTS "${ASCEND_HOME_PATH}/include")
    message(FATAL_ERROR
        "未找到 CANN 头文件目录: ${ASCEND_HOME_PATH}/include\n"
        "请先执行 source <CANN 安装目录>/bin/setenv.bash，"
        "或手动指定 -DASCEND_HOME_PATH=<CANN 根目录>")
endif()

set(ASCEND_INCLUDE_DIRS
    "${ASCEND_HOME_PATH}/include"
    "${ASCEND_HOME_PATH}/include/external"
    "${ASCEND_HOME_PATH}/include/exe_graph"
    "${ASCEND_HOME_PATH}/include/graph"
)
set(ASCEND_LIB_DIR "${ASCEND_HOME_PATH}/lib64")

message(STATUS "CANN 根目录     : ${ASCEND_HOME_PATH}")
message(STATUS "算子            : ${GCD123_OP_NAME}（Kernel 入口 ${GCD123_KERNEL_NAME}）")
message(STATUS "目标 SoC 版本   : ${GCD123_SOC_VERSION}")
message(STATUS "构建类型        : ${CMAKE_BUILD_TYPE}")

# -----------------------------------------------------------------------------
# 3. Host 侧：算子原型 / Shape 推导 / Tiling
# -----------------------------------------------------------------------------
add_library(gcd123_op_host SHARED ${GCD123_HOST_SRC})

target_include_directories(gcd123_op_host PRIVATE
    ${ASCEND_INCLUDE_DIRS}
    "${GCD123_TILING_INC}"
)

target_link_directories(gcd123_op_host PRIVATE ${ASCEND_LIB_DIR})
target_link_libraries(gcd123_op_host PRIVATE
    register
    graph
    exe_graph
    platform
    ascendcl
)

set_target_properties(gcd123_op_host PROPERTIES OUTPUT_NAME "gcd123_op_host")

# -----------------------------------------------------------------------------
# 4. Kernel 侧：AscendC 核函数
#    由 CANN 提供的 AscendC 编译框架完成 cce 编译与 SoC 架构选择
# -----------------------------------------------------------------------------
set(ASCENDC_CMAKE_DIR "${ASCEND_HOME_PATH}/compiler/tikcpp/ascendc_kernel_cmake")

if(NOT EXISTS "${ASCENDC_CMAKE_DIR}/ascendc_kernel_cmake.cmake")
    message(FATAL_ERROR
        "未找到 AscendC 编译框架: ${ASCENDC_CMAKE_DIR}/ascendc_kernel_cmake.cmake\n"
        "请确认 CANN Toolkit 安装完整（Ascend C 编译组件）")
endif()

include("${ASCENDC_CMAKE_DIR}/ascendc_kernel_cmake.cmake")

# Kernel 源码通过相对路径包含 op_host/gcd123_tiling.h，这里显式补充头文件搜索路径
ascendc_library(gcd123_kernel STATIC ${GCD123_KERNEL_SRC})
ascendc_include_directories(gcd123_kernel PRIVATE "${GCD123_TILING_INC}")

# -----------------------------------------------------------------------------
# 5. 产物收集
# -----------------------------------------------------------------------------
add_custom_target(gcd123_package ALL
    COMMAND ${CMAKE_COMMAND} -E make_directory "${GCD123_OUTPUT_DIR}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:gcd123_op_host>" "${GCD123_OUTPUT_DIR}/"
    COMMAND ${CMAKE_COMMAND} -E echo
            "[INFO] 已生成 ${GCD123_OUTPUT_DIR}/libgcd123_op_host.so"
    DEPENDS gcd123_op_host gcd123_kernel
    COMMENT "收集 gcd123 算子构建产物到 build_out/"
)
