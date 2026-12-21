# CMake 构建配置 —— atanh 算子（Ascend C）

cmake_minimum_required(VERSION 3.16.0)

project(atanh_op)

# 构建产物统一输出到工程根目录的 output/，不污染源码目录
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/output)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/output)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/output)

option(ASCEND_CANN_PACKAGE_PATH "CANN 软件包安装路径" "")
if(ASCEND_CANN_PACKAGE_PATH STREQUAL "")
    message(FATAL_ERROR
        "未指定 CANN 安装路径。请配置 -DASCEND_CANN_PACKAGE_PATH=<CANN 安装目录>，"
        "或先设置环境变量 ASCEND_TOOLKIT_HOME / ASCEND_HOME_PATH 后重新运行 build.sh。")
endif()
message(STATUS "CANN 安装路径: ${ASCEND_CANN_PACKAGE_PATH}")

# 通过 find_package 查找 CANN 算子工程编译库（提供 npu_op_* 系列接口）
find_package(ASC REQUIRED HINTS ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake)

# 设置算子包名与编译产物形态
set(package_name atanh)
npu_op_package(${package_name}
    TYPE RUN
    CONFIG
        ENABLE_SOURCE_PACKAGE True
        ENABLE_BINARY_PACKAGE True
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

# 添加 Host / Kernel 子目录进行编译
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/op_host)
    add_subdirectory(op_host)
endif()
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel)
    add_subdirectory(op_kernel)
endif()
