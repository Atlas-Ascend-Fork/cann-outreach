cmake_minimum_required(VERSION 3.13)
project(add_custom_project)

# ------------------------------------------------------------
# 加载本地 CANN 路径配置
# ------------------------------------------------------------
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/config/local_cmake.cmake")
    include("${CMAKE_CURRENT_SOURCE_DIR}/config/local_cmake.cmake")
endif()

if(NOT DEFINED ASCEND_INSTALL_PATH OR ASCEND_INSTALL_PATH STREQUAL "")
    message(FATAL_ERROR
        "ASCEND_INSTALL_PATH 未设置。请在 config/local_cmake.cmake 中填写 CANN 安装路径。")
endif()

message(STATUS "ASCEND_INSTALL_PATH   = ${ASCEND_INSTALL_PATH}")
message(STATUS "ASCEND_GCC_TOOLCHAIN  = ${ASCEND_GCC_TOOLCHAIN}")

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ------------------------------------------------------------
# 子目录
# ------------------------------------------------------------
add_subdirectory(op_host)

# 设备核：生产流程由 ATC / 算子开发工具链依据 op_graph/add_custom.json 编译；
# 仅在 AscendC 编译器（ccec）环境下加 -DBUILD_KERNEL=ON 做独立编译验证
option(BUILD_KERNEL "Standalone compile device kernel (needs AscendC compiler env)" OFF)
if(BUILD_KERNEL)
    add_subdirectory(op_kernel)
endif()

enable_testing()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/CMakeLists.txt")
    add_subdirectory(test)
endif()
