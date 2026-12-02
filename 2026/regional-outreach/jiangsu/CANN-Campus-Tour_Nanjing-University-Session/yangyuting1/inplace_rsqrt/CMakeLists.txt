# InplaceRsqrt 自定义算子工程 CMakeLists（升级版）
cmake_minimum_required(VERSION 3.16)
project(inplace_rsqrt)

set(CMAKE_CXX_STANDARD 14)

# 由 build.sh 传入：
#   -DCANN_PATH=/usr/local/Ascend/ascend-toolkit/latest
#   -DASCEND_PRODUCT=Ascend910B / Ascend310B ...
set(CANN_PATH "" CACHE PATH "CANN toolkit root")
set(ASCEND_PRODUCT "Ascend910B" CACHE STRING "Target SoC")

include_directories(
    ${CANN_PATH}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
)

link_directories(${CANN_PATH}/lib64)

# ---------------- Host 侧：算子动态库 ----------------
add_library(inplace_rsqrt SHARED
    op_host/inplace_rsqrt.cpp
)
target_link_libraries(inplace_rsqrt PRIVATE
    register
    graph
    ascendcl
    tiling_api
    c_sec
)
target_compile_definitions(inplace_rsqrt PRIVATE ASCEND_PRODUCT=${ASCEND_PRODUCT})

# ---------------- 测试目标：显式开启才有 ----------------
option(BUILD_RSQRT_TEST "build ACL test binary" OFF)
if(BUILD_RSQRT_TEST)
    add_executable(inplace_rsqrt_test test/inplace_rsqrt_test.cpp)
    target_link_libraries(inplace_rsqrt_test PRIVATE ascendcl pthread)
endif()

install(TARGETS inplace_rsqrt LIBRARY DESTINATION lib)
