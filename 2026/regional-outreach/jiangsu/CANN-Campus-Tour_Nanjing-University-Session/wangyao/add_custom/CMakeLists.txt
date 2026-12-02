# =============================================================================
# CMakeLists.txt — add_custom 算子工程构建配置
#
# 构建内容：
#   1. Host 侧：op_host/add_custom.cpp（算子原型注册、Shape/DataType 推导、
#      Tiling 计算）编译为静态库 add_custom_op_host，用于编译检查与交付。
#   2. Kernel 侧：op_kernel/add_custom.cpp 必须使用 CANN 提供的 Ascend C
#      编译框架（compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake）编译，
#      由 ascendc_library() 注入 AI Core 架构相关选项并产出静态库
#      add_custom_kernel。
#
# 说明：自定义算子安装包（custom_opp_*.run）由 CANN 的算子打包工具基于上述
#       产物生成；本工程负责源码、编译配置与编译入口。
# =============================================================================
cmake_minimum_required(VERSION 3.16)
project(add_custom LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ------------------------------------------------------------------ CANN 路径
if (NOT DEFINED ASCEND_CANN_PACKAGE_PATH OR "${ASCEND_CANN_PACKAGE_PATH}" STREQUAL "")
    if (DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}")
    else()
        set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    endif()
endif()
set(ASCEND_CANN_PACKAGE_PATH "${ASCEND_CANN_PACKAGE_PATH}" CACHE PATH "CANN 软件包安装路径")

if (NOT DEFINED ASCEND_COMPUTE_UNIT)
    set(ASCEND_COMPUTE_UNIT "ascend910b" CACHE STRING "目标 SoC 型号（如 ascend910b / ascend910_93）")
endif()

message(STATUS "ASCEND_CANN_PACKAGE_PATH = ${ASCEND_CANN_PACKAGE_PATH}")
message(STATUS "ASCEND_COMPUTE_UNIT      = ${ASCEND_COMPUTE_UNIT}")

if (NOT EXISTS "${ASCEND_CANN_PACKAGE_PATH}")
    message(WARNING "CANN 路径 ${ASCEND_CANN_PACKAGE_PATH} 不存在，请检查 -DASCEND_CANN_PACKAGE_PATH 或环境变量 ASCEND_HOME_PATH")
endif()

# ------------------------------------------------------------------ Host 侧
option(ADD_CUSTOM_BUILD_HOST "编译 Host 侧算子代码" ON)

if (ADD_CUSTOM_BUILD_HOST)
    add_library(add_custom_op_host STATIC
        ${CMAKE_CURRENT_SOURCE_DIR}/op_host/add_custom.cpp
    )
    set_target_properties(add_custom_op_host PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_include_directories(add_custom_op_host PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/op_host
        ${ASCEND_CANN_PACKAGE_PATH}/include
        ${ASCEND_CANN_PACKAGE_PATH}/include/external
        ${ASCEND_CANN_PACKAGE_PATH}/compiler/include
    )
    target_compile_options(add_custom_op_host PRIVATE -O2 -Wall)
endif()

# ------------------------------------------------------------------ Kernel 侧
option(ADD_CUSTOM_BUILD_KERNEL "编译 Kernel 侧 Ascend C 代码" ON)

# CANN 8.x 及之后版本的 Ascend C 编译框架位置（不同发行包布局略有差异，逐一探测）
set(ASCENDC_CMAKE_FILE "")
foreach (candidate
        "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake"
        "${ASCEND_CANN_PACKAGE_PATH}/ascendc_devkit/tikcpp/samples/cmake/ascendc.cmake"
        "${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
    if (EXISTS "${candidate}")
        set(ASCENDC_CMAKE_FILE "${candidate}")
        break()
    endif()
endforeach()

if (ADD_CUSTOM_BUILD_KERNEL)
    if (ASCENDC_CMAKE_FILE)
        message(STATUS "Ascend C cmake framework: ${ASCENDC_CMAKE_FILE}")
        set(SOC_VERSION ${ASCEND_COMPUTE_UNIT})
        include("${ASCENDC_CMAKE_FILE}")
        ascendc_library(add_custom_kernel STATIC
            ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/add_custom.cpp
        )
    else()
        message(WARNING "未找到 ascendc.cmake，跳过 Kernel 侧编译；"
                        "请确认 CANN 工具链已安装并 source set_env.sh")
    endif()
endif()

# ------------------------------------------------------------------ 安装
if (TARGET add_custom_op_host)
    install(TARGETS add_custom_op_host ARCHIVE DESTINATION lib)
endif()
if (TARGET add_custom_kernel)
    install(TARGETS add_custom_kernel ARCHIVE DESTINATION lib)
endif()
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/README.md DESTINATION .)
