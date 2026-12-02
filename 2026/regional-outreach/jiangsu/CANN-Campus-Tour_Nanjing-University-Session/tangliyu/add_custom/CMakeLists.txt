# =============================================================================
# InplaceRsqrt 算子构建配置
#
# 方式一（推荐）：直接执行 ./build.sh
# 方式二：使用 CMake（依赖 CANN 的 ascendc 工具链）
#   mkdir -p build && cd build
#   cmake .. -DARCH=ascend910b1
#   make
# =============================================================================
cmake_minimum_required(VERSION 3.12)
project(InplaceRsqrt LANGUAGES CXX)

set(ARCH "ascend910b1" CACHE STRING "Ascend SoC architecture")
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED ENV{ASCEND_TOOLKIT_HOME})
    message(FATAL_ERROR "ASCEND_TOOLKIT_HOME 未设置，请先 source CANN 环境脚本 set_env.sh")
endif()

set(ASCEND_INCLUDE "$ENV{ASCEND_TOOLKIT_HOME}/include")
set(ASCEND_LIB64 "$ENV{ASCEND_TOOLKIT_HOME}/lib64")

# ---- Kernel 侧：ccec 编译为设备目标文件 --------------------------------------
set(KERNEL_OBJ "${CMAKE_BINARY_DIR}/kernel/inplace_rsqrt.o")
add_custom_command(
    OUTPUT "${KERNEL_OBJ}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/kernel"
    COMMAND ccec -c -O3 -std=c++17
            --cce-aicore-arch=${ARCH}
            -I"${CMAKE_SOURCE_DIR}/op_host"
            -I"${ASCEND_INCLUDE}"
            -o "${KERNEL_OBJ}"
            "${CMAKE_SOURCE_DIR}/op_kernel/inplace_rsqrt.cpp"
    DEPENDS "${CMAKE_SOURCE_DIR}/op_kernel/inplace_rsqrt.cpp"
            "${CMAKE_SOURCE_DIR}/op_host/inplace_rsqrt_tiling.h"
    COMMENT "Compiling AscendC kernel (ccec, arch=${ARCH})"
)
add_custom_target(inplace_rsqrt_kernel ALL DEPENDS "${KERNEL_OBJ}")

# ---- Host 侧：g++ 编译并链接 Kernel 目标文件 ---------------------------------
add_executable(inplace_rsqrt
    op_host/inplace_rsqrt.cpp
    op_host/main.cpp
)
add_dependencies(inplace_rsqrt inplace_rsqrt_kernel)
target_include_directories(inplace_rsqrt PRIVATE
    "${CMAKE_SOURCE_DIR}/op_host"
    "${ASCEND_INCLUDE}"
)
target_link_libraries(inplace_rsqrt PRIVATE
    "${KERNEL_OBJ}"
    "${ASCEND_LIB64}/libascendcl.so"
)
