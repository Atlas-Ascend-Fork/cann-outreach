cmake_minimum_required(VERSION 3.10)
project(atanh LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---- CANN toolkit path ----
if (DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
else ()
    set(ASCEND_HOME_PATH /usr/local/Ascend/ascend-toolkit/latest)
endif ()

# ---- target SoC (override with -DSOC_VERSION=<soc>) ----
if (NOT DEFINED SOC_VERSION)
    set(SOC_VERSION Ascend910B1)
endif ()

include_directories(
    ${ASCEND_HOME_PATH}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
)
link_directories(${ASCEND_HOME_PATH}/lib64)

# ============ 1. op_host: Tiling + op registration (host .so) ============
file(GLOB OP_HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)
add_library(cust_atanh_host SHARED ${OP_HOST_SRC})
# NOTE: linked library names may vary slightly between CANN versions
target_link_libraries(cust_atanh_host
    opdef
    tiling_base
    ge_common
    graph
)
set_target_properties(cust_atanh_host PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
)

# ============ 2. op_kernel: AscendC kernel (.o) ============
set(AICPU_COMPILER ${ASCEND_HOME_PATH}/bin/aicpu_compiler)
set(KERNEL_OBJ_DIR ${CMAKE_BINARY_DIR}/kernel)
file(MAKE_DIRECTORY ${KERNEL_OBJ_DIR})

add_custom_command(
    OUTPUT ${KERNEL_OBJ_DIR}/atanh.o
    COMMAND ${AICPU_COMPILER}
        --soc=${SOC_VERSION}
        -I ${ASCEND_HOME_PATH}/include
        -I ${CMAKE_CURRENT_SOURCE_DIR}/op_host
        -I ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
        --std=c++14
        --opt=3
        -o ${KERNEL_OBJ_DIR}/atanh.o
        ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/atanh.cpp
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/atanh.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/op_host/atanh_tiling.h
    COMMENT "Compiling atanh AscendC kernel for ${SOC_VERSION}"
)
add_custom_target(atanh_kernel ALL DEPENDS ${KERNEL_OBJ_DIR}/atanh.o)
