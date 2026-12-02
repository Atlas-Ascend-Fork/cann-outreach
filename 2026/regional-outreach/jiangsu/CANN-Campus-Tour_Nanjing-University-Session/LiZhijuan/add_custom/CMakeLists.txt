cmake_minimum_required(VERSION 3.16)
project(add_custom)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# CANN 工具链路径，可通过 -DCANN_ROOT=xxx 覆盖
if(NOT DEFINED CANN_ROOT)
    set(CANN_ROOT "/usr/local/Ascend/ascend-toolkit/latest")
endif()

# NPU 架构版本，可通过 -DNPU_ARCH=xxx 覆盖（如 dav-2201 对应 Atlas A2/910B）
if(NOT DEFINED NPU_ARCH)
    set(NPU_ARCH "dav-2201")
endif()

# ---------- Kernel 侧：使用 bisheng 编译 Ascend C ----------
add_custom_command(OUTPUT add_custom_kernel.o
    COMMAND bisheng -c -x asc ${CMAKE_SOURCE_DIR}/op_kernel/add_custom.cpp
            -I ${CMAKE_SOURCE_DIR}/op_host
            -o add_custom_kernel.o --npu-arch=${NPU_ARCH}
    DEPENDS op_kernel/add_custom.cpp op_host/add_custom_tiling.h
    COMMENT "Compiling Ascend C kernel (bisheng)...")
add_custom_target(kernel ALL DEPENDS add_custom_kernel.o)

# ---------- Host 侧：编译算子动态库 ----------
file(GLOB HOST_SRC ${CMAKE_SOURCE_DIR}/op_host/*.cpp)
add_library(add_custom SHARED ${HOST_SRC})
target_include_directories(add_custom PRIVATE ${CMAKE_SOURCE_DIR}/op_host)
target_compile_options(add_custom PRIVATE -Wall)
