cmake_minimum_required(VERSION 3.16)
project(Relu)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CANN 包路径, 可通过 -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest 覆盖
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()

set(ASCEND_INC "${ASCEND_CANN_PACKAGE_PATH}/include")
set(ASCEND_LIB "${ASCEND_CANN_PACKAGE_PATH}/lib64")

include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${ASCEND_INC}
    ${ASCEND_INC}/tiling
    ${ASCEND_INC}/tiling/platform
)

# ---------- Host 侧: tiling 实现 ----------
add_library(relu_host SHARED op_host/relu.cpp)
target_include_directories(relu_host PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/op_host)
target_link_directories(relu_host PRIVATE ${ASCEND_LIB})
target_link_libraries(relu_host PRIVATE tiling_api cce_ops_stub register graph base)

# ---------- Kernel 侧: AscendC kernel ----------
# 使用 CANN 提供的 ascendc_library 目标编译 kernel (由 CANN toolkit 的 cmake 模块提供)
include(${ASCEND_CANN_PACKAGE_PATH}/tools/cmake/ascend.cmake)
if(COMMAND ascendc_library)
    ascendc_library(relu_kernel STATIC op_kernel/relu.cpp)
    target_include_directories(relu_kernel PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/op_host)
else()
    # 兜底: 交给 build.sh 调用 CANN 的 bash build 脚本流程
    message(STATUS "ascendc_library not found, build.sh will drive the kernel build directly.")
endif()
