cmake_minimum_required(VERSION 3.16)
project(add_custom)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CANN toolkit root, e.g. /usr/local/Ascend/ascend-toolkit/latest
if (NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest" CACHE PATH "CANN toolkit install path")
endif()

# target soc version, e.g. Ascend910B1 / Ascend310B1, set from environment
if (NOT DEFINED ASCEND_SOC_VERSION)
    set(ASCEND_SOC_VERSION "Ascend910B1" CACHE STRING "SoC version")
endif()

set(CUSTOM_OPS_PATH "${CMAKE_CURRENT_SOURCE_DIR}")
set(OP_HOST_DIR "${CMAKE_CURRENT_SOURCE_DIR}/op_host")
set(OP_KERNEL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel")

# ---------- Host side: build operator framework library ----------
add_library(cust_opframework SHARED)
add_library(cust_optiling SHARED)
target_sources(cust_optiling PRIVATE
    ${OP_HOST_DIR}/add_custom_tiling.cpp
)
target_include_directories(cust_optiling PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${OP_HOST_DIR}
)
target_link_directories(cust_optiling PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/lib64
    ${ASCEND_CANN_PACKAGE_PATH}/lib64/stub
)
target_link_libraries(cust_optiling PRIVATE
    ascendcl
    c_sec
    register
    tiling_api
)

target_sources(cust_opframework PRIVATE
    ${OP_HOST_DIR}/add_custom.cpp
)
target_include_directories(cust_opframework PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${OP_HOST_DIR}
)
target_link_directories(cust_opframework PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/lib64
    ${ASCEND_CANN_PACKAGE_PATH}/lib64/stub
)
target_link_libraries(cust_opframework PRIVATE
    ascendcl
    c_sec
    register
)

# ---------- Kernel side: build device binary (ai_c) ----------
add_executable(add_custom_kernel)
target_sources(add_custom_kernel PRIVATE
    ${OP_KERNEL_DIR}/add_custom.cpp
)
target_include_directories(add_custom_kernel PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${OP_HOST_DIR}
)
target_compile_options(add_custom_kernel PRIVATE
    -O2 -std=c++17
    --target=aic-${ASCEND_SOC_VERSION}
    -DHAVE_SYS_MMAN_H=0
)
target_link_options(add_custom_kernel PRIVATE
    --target=aic-${ASCEND_SOC_VERSION}
    -Wl,--whole-archive
)
