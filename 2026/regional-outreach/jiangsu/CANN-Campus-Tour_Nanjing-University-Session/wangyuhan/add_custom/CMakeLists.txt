# add_custom 算子工程构建配置
#
# 依赖环境：已安装 CANN Toolkit（含 Ascend C 编译器 ascendc）的 Ascend 环境
# 构建入口：build.sh（内部就是调用 cmake + make，这里不做复杂封装）
# 注意：本工程只负责“生成完整工程文件”，未在无 Ascend 设备的机器上编译验证。

cmake_minimum_required(VERSION 3.16.0)
project(add_custom LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---------------------------------------------------------------------------
# 1. 定位 CANN Toolkit
#    优先使用环境变量 ASCEND_HOME_PATH，未设置时回退到默认安装路径。
# ---------------------------------------------------------------------------
if(NOT DEFINED ASCEND_HOME_PATH OR ASCEND_HOME_PATH STREQUAL "")
    if(DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
    else()
        set(ASCEND_HOME_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    endif()
endif()

if(NOT EXISTS ${ASCEND_HOME_PATH})
    message(FATAL_ERROR "找不到 CANN Toolkit：${ASCEND_HOME_PATH}，请先设置 ASCEND_HOME_PATH")
endif()

message(STATUS "ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}")

# ---------------------------------------------------------------------------
# 2. 加载 Ascend C Kernel 构建能力
#    该 cmake 模块提供 ascendc 编译器路径与 kernel 编译规则。
#    不同 CANN 版本的模块路径略有差异，若找不到可改为
#    ${ASCEND_HOME_PATH}/compiler/tikcpp/ascendc_kernel_cmake/ascendc_kernel_cmake.cmake
# ---------------------------------------------------------------------------
include(${ASCEND_HOME_PATH}/compiler/tikcpp/ascendc_kernel_cmake/ascendc_kernel_cmake.cmake)

# ---------------------------------------------------------------------------
# 3. 算子源码与头文件路径
# ---------------------------------------------------------------------------
set(OP_HOST_SRC   ${CMAKE_CURRENT_SOURCE_DIR}/op_host/add_custom.cpp)
set(OP_KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/add_custom.cpp)
set(OP_TILING_HDR ${CMAKE_CURRENT_SOURCE_DIR}/op_host/add_custom_tiling.h)

# Kernel 侧需要引用 op_host 下的 tiling 头文件
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
)

link_directories(
    ${ASCEND_HOME_PATH}/lib64
    ${ASCEND_HOME_PATH}/runtime/lib64
)

# ---------------------------------------------------------------------------
# 4. 编译 Kernel 二进制（.o / .json)，由 ascendc 工具链完成
#    SOC_VERSION 通过 build.sh 以 -DSOC_VERSION=xxx 传入，例如 ascend910b1
# ---------------------------------------------------------------------------
if(NOT DEFINED SOC_VERSION)
    set(SOC_VERSION "ascend910b1")
endif()

ascendc_kernel_add_kernel_object(
    TARGET      add_custom_kernel
    KERNEL_SRC  ${OP_KERNEL_SRC}
    SOC_VERSION ${SOC_VERSION}
    INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/op_host
)

# ---------------------------------------------------------------------------
# 5. 编译 Host 侧库（tiling 注册、shape 推导）
# ---------------------------------------------------------------------------
add_library(add_custom_op_host SHARED ${OP_HOST_SRC})
target_include_directories(add_custom_op_host PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ASCEND_HOME_PATH}/include
    ${ASCEND_HOME_PATH}/include/external
)
target_link_libraries(add_custom_op_host PRIVATE
    register
    tiling_api
    platform
    ascend_protobuf
    c_sec
    pthread
)

# ---------------------------------------------------------------------------
# 6. 打包产物：kernel .o + host .so 放到 build_out/
# ---------------------------------------------------------------------------
set(BUILD_OUT ${CMAKE_CURRENT_SOURCE_DIR}/build_out)
add_custom_target(package ALL
    COMMAND ${CMAKE_COMMAND} -E make_directory ${BUILD_OUT}
    COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE:add_custom_op_host> ${BUILD_OUT}
    DEPENDS add_custom_op_host
    COMMENT "打包 add_custom 算子产物到 build_out/"
)

message(STATUS "add_custom 工程配置完成，SOC_VERSION = ${SOC_VERSION}")
