# ---------------------------------------------------------------------------
# InplaceRsqrt 算子工程构建配置
#   - 依赖 CANN toolkit 环境变量 ASCEND_HOME_PATH
#   - 使用 ascendc_kernel_cmake 的 ascendc_library() 同时编译 Host 与 Kernel
# ---------------------------------------------------------------------------
cmake_minimum_required(VERSION 3.16)
project(inplace_rsqrt CXX)

set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}")
if(NOT ASCEND_HOME_PATH)
    set(ASCEND_HOME_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()

set(ASCEND_CMAKE "${ASCEND_HOME_PATH}/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
if(NOT EXISTS "${ASCEND_CMAKE}")
    message(FATAL_ERROR "找不到 ${ASCEND_CMAKE}，请检查 ASCEND_HOME_PATH=${ASCEND_HOME_PATH}")
endif()
include(${ASCEND_CMAKE})

set(HOST_SRC
    op_host/inplace_rsqrt_def.cpp
    op_host/inplace_rsqrt_infershape.cpp
    op_host/inplace_rsqrt_tiling.cpp
)
set(KERNEL_SRC
    op_kernel/inplace_rsqrt.cpp
)

ascendc_library(inplace_rsqrt SHARED ${HOST_SRC} ${KERNEL_SRC})

target_include_directories(inplace_rsqrt PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
)
target_compile_options(inplace_rsqrt PRIVATE -O2)

install(TARGETS inplace_rsqrt LIBRARY DESTINATION lib)
