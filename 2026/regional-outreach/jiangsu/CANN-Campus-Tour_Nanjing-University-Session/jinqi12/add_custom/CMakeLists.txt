# add_custom 算子工程构建配置
cmake_minimum_required(VERSION 3.16.0)
project(add_custom)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest" CACHE PATH "CANN package path")
endif()

add_definitions(-D_GLIBCXX_USE_CXX11_ABI=0)

# Host 侧：编译算子宿主库 (custom_op_proto / custom_tiling)
file(GLOB OP_HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)
add_library(cust_opproto SHARED ${OP_HOST_SRC})
target_include_directories(cust_opproto PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/include/graph
    ${ASCEND_CANN_PACKAGE_PATH}/include/ge
)

# Kernel 侧：使用 AscendC 编译接口交叉编译 (在昇腾环境下执行)
find_program(ASCENDC_COMPILER
    NAMES ascendc_kernel_compile mdk aclop
    HINTS ${ASCEND_CANN_PACKAGE_PATH}/bin
)
message(STATUS "CANN package path: ${ASCEND_CANN_PACKAGE_PATH}")
