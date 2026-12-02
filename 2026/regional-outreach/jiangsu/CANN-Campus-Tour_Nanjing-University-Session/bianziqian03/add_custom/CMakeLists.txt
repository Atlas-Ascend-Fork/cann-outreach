cmake_minimum_required(VERSION 3.16.0)
project(add_custom)

set(CMAKE_BUILD_TYPE "Release")
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "-std=c++17 -O3 -fPIC")

# CANN 包路径：可通过 -DASCEND_CANN_PACKAGE_PATH=... 覆盖
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()

# 目标芯片型号：可通过 -DSOC_VERSION=... 覆盖（如 ascend910b / ascend310b）
if(NOT DEFINED SOC_VERSION)
    set(SOC_VERSION "ascend910b")
endif()

set(HOST_DIR  ${CMAKE_CURRENT_SOURCE_DIR}/op_host)
set(KERNEL_DIR ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel)

# ---------------- Host 侧：算子原型 + Tiling ----------------
file(GLOB HOST_SOURCES ${HOST_DIR}/*.cpp)
add_library(add_custom SHARED ${HOST_SOURCES})
target_include_directories(add_custom PRIVATE
    ${HOST_DIR}
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/include/graph
    ${ASCEND_CANN_PACKAGE_PATH}/include/registers
)
target_link_directories(add_custom PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/lib64)
target_link_libraries(add_custom PRIVATE
    register
    tiling
)

# ---------------- Kernel 侧：Ascend C Kernel ----------------
enable_language(ASCENDC)
file(GLOB KERNEL_SOURCES ${KERNEL_DIR}/*.cpp)
add_ascendc_library(add_custom_kernel SHARED ${KERNEL_SOURCES})
target_include_directories(add_custom_kernel PRIVATE
    ${HOST_DIR}
    ${ASCEND_CANN_PACKAGE_PATH}/include
)

# ---------------- 安装 ----------------
# 产物安装到 CANN 自定义算子 vendor 目录，便于 acl / atc 直接加载。
set(VENDOR_DIR ${ASCEND_CANN_PACKAGE_PATH}/opp/vendors/add_custom)
install(TARGETS add_custom
        LIBRARY DESTINATION ${VENDOR_DIR}/op_impl/cpu/aicpu/kernel)
install(TARGETS add_custom_kernel
        LIBRARY DESTINATION ${VENDOR_DIR}/op_impl/ai_core/tbe/kernel)
