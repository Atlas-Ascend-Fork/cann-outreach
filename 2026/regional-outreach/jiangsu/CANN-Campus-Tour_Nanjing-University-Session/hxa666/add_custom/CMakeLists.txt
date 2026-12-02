cmake_minimum_required(VERSION 3.16)
project(add_custom)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE "Release")

# CANN Toolkit 安装路径，可通过 -DASCEND_CANN_PACKAGE_PATH=xxx 覆盖
if (NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest" CACHE PATH "CANN Toolkit install path")
endif()
message(STATUS "ASCEND_CANN_PACKAGE_PATH: ${ASCEND_CANN_PACKAGE_PATH}")

# 目标芯片型号（用于算子包命名），可通过 -DSOC_VERSION=xxx 覆盖
if (NOT DEFINED SOC_VERSION)
    set(SOC_VERSION "Ascend910B1" CACHE STRING "SoC version, e.g. Ascend910B1 / Ascend910A")
endif()
message(STATUS "SOC_VERSION: ${SOC_VERSION}")

# ============================================================
# Host 侧：算子原型注册 + Tiling 实现 -> libcust_op_host.so
# ============================================================
file(GLOB HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)

add_library(cust_op_host SHARED ${HOST_SRC})
target_include_directories(cust_op_host PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
)
target_compile_options(cust_op_host PRIVATE
    -Wno-deprecated-declarations
    -fPIC
)

# ============================================================
# Kernel 侧：AI Core 源码
# add_custom.cpp 为 AICore 目标代码，不参与本机编译；
# 构建时将其拷贝进算子包 src 目录，部署阶段由 CANN 工具链
# 以 AICore 编译选项编译为二进制。
# ============================================================
file(GLOB KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)

add_custom_target(op_kernel_src ALL
    COMMAND ${CMAKE_COMMAND} -E make_directory
            ${CMAKE_CURRENT_BINARY_DIR}/op_kernel
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${KERNEL_SRC}
            ${CMAKE_CURRENT_BINARY_DIR}/op_kernel/
    COMMENT "Packaging kernel sources into ${CMAKE_CURRENT_BINARY_DIR}/op_kernel"
    SOURCES ${KERNEL_SRC}
)

# ============================================================
# 安装：构建产物统一输出到 build_out/dist，形成标准算子包布局
# ============================================================
install(TARGETS cust_op_host
        LIBRARY DESTINATION ${CMAKE_INSTALL_PREFIX}/dist/lib
)
install(FILES op_host/add_custom_tiling.h
        DESTINATION ${CMAKE_INSTALL_PREFIX}/dist/op_host
)
install(DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/op_kernel
        DESTINATION ${CMAKE_INSTALL_PREFIX}/dist
)
install(DIRECTORY scripts/
        DESTINATION ${CMAKE_INSTALL_PREFIX}/dist/scripts
        FILES_MATCHING
        PATTERN "*.py"
        PATTERN "*.sh"
)
