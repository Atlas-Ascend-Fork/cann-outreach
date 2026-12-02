# ============================================================================
# atanh 自定义算子构建配置
# Host 侧：编译为动态库（含 Shape 推导与 Tiling 实现）
# Kernel 侧：优先使用 CANN Toolkit 提供的 ascendc cmake helper 编译 AI Core 代码
# ============================================================================
cmake_minimum_required(VERSION 3.16.0)
project(atanh LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()
message(STATUS "ASCEND_CANN_PACKAGE_PATH = ${ASCEND_CANN_PACKAGE_PATH}")

# ---------------- Host 侧 ----------------
file(GLOB OP_HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)

add_library(atanh_host SHARED ${OP_HOST_SRC})
target_include_directories(atanh_host PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/include/graph
    ${ASCEND_CANN_PACKAGE_PATH}/include/ge
    ${ASCEND_CANN_PACKAGE_PATH}/include/tiling
    ${ASCEND_CANN_PACKAGE_PATH}/include/tiling/platform
    ${ASCEND_CANN_PACKAGE_PATH}/include/register
    ${ASCEND_CANN_PACKAGE_PATH}/include/ops
)
target_link_libraries(atanh_host PRIVATE
    -L${ASCEND_CANN_PACKAGE_PATH}/lib64
    -lgraph -lge_runner -lregister -lplatform -lerror_manager
)

# ---------------- Kernel 侧 ----------------
file(GLOB OP_KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)

# CANN Toolkit 提供的 AscendC 编译 helper（若存在则启用）
list(APPEND CMAKE_MODULE_PATH "${ASCEND_CANN_PACKAGE_PATH}/compiler/cmake")

if(COMMAND ascendc_library)
    ascendc_library(atanh_kernel STATIC ${OP_KERNEL_SRC})
    message(STATUS "Kernel will be built by ascendc_library helper.")
else()
    # 环境无 helper 时仅做语法检查级别提示，不影响 Host 侧构建
    add_library(atanh_kernel INTERFACE)
    target_include_directories(atanh_kernel INTERFACE
        ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
        ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    )
    message(WARNING "ascendc_library helper not found; kernel source is "
                    "packaged for offline compile with the CANN toolkit.")
endif()
