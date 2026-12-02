# add_custom 算子构建配置
# 使用 CANN 提供的 toolkit 工具链交叉编译 Host/Kernel 代码,
# 本文件由 build.sh 调用, 通常无需手动执行 cmake。

cmake_minimum_required(VERSION 3.16)

project(add_custom)

set(CMAKE_BUILD_TYPE "Release")
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CANN 安装路径, 可通过环境变量 ASCEND_HOME_PATH 覆盖
if (NOT ASCEND_HOME_PATH)
    set(ASCEND_HOME_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()
if (NOT EXISTS ${ASCEND_HOME_PATH})
    message(FATAL_ERROR "CANN toolkit not found at ${ASCEND_HOME_PATH}, please set ASCEND_HOME_PATH")
endif()

set(CANN_INSTALL_DIR ${ASCEND_HOME_PATH})

# 编译产物输出目录
set(BUILD_OUT_DIR ${CMAKE_CURRENT_SOURCE_DIR}/build_out)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${BUILD_OUT_DIR})
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${BUILD_OUT_DIR})
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${BUILD_OUT_DIR})

message(STATUS "CANN install dir: ${CANN_INSTALL_DIR}")

# Host 侧算子实现 -> libcust_ops_ptapi / 算子原型库
file(GLOB_RECURSE OP_HOST_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)
add_library(cust_add_custom SHARED ${OP_HOST_SOURCES})
target_include_directories(cust_add_custom PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CANN_INSTALL_DIR}/include
    ${CANN_INSTALL_DIR}/include/graph
    ${CANN_INSTALL_DIR}/include/ge
    ${CANN_INSTALL_DIR}/include/exe_graph
    ${CANN_INSTALL_DIR}/include/register
    ${CANN_INSTALL_DIR}/include/runtime
    ${CANN_INSTALL_DIR}/include/tune
    ${CANN_INSTALL_DIR}/include/profiler
    ${CANN_INSTALL_DIR}/include/dvpp
    ${CANN_INSTALL_DIR}/include/acl
    ${CANN_INSTALL_DIR}/include/acl/til
    ${CANN_INSTALL_DIR}/include/aicpu
    ${CANN_INSTALL_DIR}/include/aicpu/proto
)
target_link_directories(cust_add_custom PRIVATE
    ${CANN_INSTALL_DIR}/lib64
    ${CANN_INSTALL_DIR}/lib64/stub
)
target_link_libraries(cust_add_custom PRIVATE
    graph
    ge_runner
    register
    platform
    dl
)

# Kernel 侧算子实现 -> 交给 CANN 的 mkij 用于生成 .o 与算子二进制
set(KERNEL_SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel)

install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
        DESTINATION ${BUILD_OUT_DIR}/sources
        FILES_MATCHING
        PATTERN "*.cpp"
        PATTERN "*.h")
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/op_host
        DESTINATION ${BUILD_OUT_DIR}/sources
        FILES_MATCHING
        PATTERN "*.cpp"
        PATTERN "*.h")
