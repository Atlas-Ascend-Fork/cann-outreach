cmake_minimum_required(VERSION 3.5.1)
project(Relu)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# CANN Toolkit 安装路径，可用 -DASCEND_CANN_PACKAGE_PATH=... 覆盖
set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest"
        CACHE PATH "CANN toolkit install path")

set(HOST_DIR ${CMAKE_CURRENT_SOURCE_DIR}/op_host)
set(KERNEL_DIR ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel)

file(GLOB HOST_SRC_FILES CONFIGURE_DEPENDS ${HOST_DIR}/*.cpp)
file(GLOB KERNEL_SRC_FILES CONFIGURE_DEPENDS ${KERNEL_DIR}/*.cpp)

# ---------------- Host 侧 ----------------
# 算子注册与 tiling 实现，编译为共享库（自定义算子部署时被加载）
add_library(relu_host SHARED ${HOST_SRC_FILES})
target_include_directories(relu_host PRIVATE
        ${HOST_DIR}
        ${ASCEND_CANN_PACKAGE_PATH}/include
        ${ASCEND_CANN_PACKAGE_PATH}/include/graph
        ${ASCEND_CANN_PACKAGE_PATH}/include/runtime
        ${ASCEND_CANN_PACKAGE_PATH}/include/register)
target_link_libraries(relu_host PRIVATE
        ${ASCEND_CANN_PACKAGE_PATH}/lib64/libgraph.so
        ${ASCEND_CANN_PACKAGE_PATH}/lib64/libregister.so)

# ---------------- Kernel 侧 ----------------
# ascendc_library 由 CANN Toolkit 提供的 CMake 模块定义，
# 用于将 Kernel 源码交叉编译为 AI Core 二进制
if(COMMAND ascendc_library)
    ascendc_library(relu_kernel STATIC ${KERNEL_SRC_FILES})
else()
    add_library(relu_kernel STATIC ${KERNEL_SRC_FILES})
    target_include_directories(relu_kernel PRIVATE
            ${KERNEL_DIR}
            ${HOST_DIR}
            ${ASCEND_CANN_PACKAGE_PATH}/include)
    target_compile_options(relu_kernel PRIVATE -fno-exceptions)
endif()

# ---------------- 安装 ----------------
set(CMAKE_INSTALL_PREFIX ${CMAKE_CURRENT_SOURCE_DIR}/build_out
        CACHE STRING "install prefix" FORCE)
install(TARGETS relu_host DESTINATION op_host)
install(TARGETS relu_kernel DESTINATION op_kernel)
