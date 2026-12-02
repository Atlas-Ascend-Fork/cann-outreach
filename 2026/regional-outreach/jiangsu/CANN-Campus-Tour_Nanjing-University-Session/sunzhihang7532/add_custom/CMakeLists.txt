cmake_minimum_required(VERSION 3.16)
project(add_custom)

option(CANN_PATH "CANN 安装路径" "/usr/local/Ascend/ascend-toolkit/latest")
option(SOC_VERSION "昇腾芯片版本，如 ascend910b" "ascend910b")
option(PRODUCT_TYPE "产品类型（内核侧编译使用）" "")

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if (NOT DEFINED CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CUSTOM_SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR})
set(OP_HOST_DIR ${CUSTOM_SRC_DIR}/op_host)
set(OP_KERNEL_DIR ${CUSTOM_SRC_DIR}/op_kernel)

# 1) host 侧编译：生成算子信息库 libadd_custom.so
file(GLOB_RECURSE OP_HOST_SRC ${OP_HOST_DIR}/*.cpp)
add_library(add_custom SHARED ${OP_HOST_SRC})
target_include_directories(add_custom PRIVATE
    ${OP_HOST_DIR}
    ${CANN_PATH}/include
    ${CANN_PATH}/include/graph
    ${CANN_PATH}/include/ge
)
target_link_directories(add_custom PRIVATE
    ${CANN_PATH}/lib64
    ${CANN_PATH}/lib64/stub
)
target_link_libraries(add_custom PRIVATE
    graph
    ge_runner
    ascend_hal_stub
    tiling_stub
    c_sec
)

# 2) kernel 侧编译：调用 CANN 的 kernel 编译脚本生成 .o
find_program(CANN_BISHENG
    NAMES bisheng_compiler
    PATHS ${CANN_PATH}/compiler/ccec_compiler/bin
    NO_DEFAULT_PATH)

message(STATUS "CANN_PATH      = ${CANN_PATH}")
message(STATUS "SOC_VERSION    = ${SOC_VERSION}")
message(STATUS "bisheng_compiler = ${CANN_BISHENG}")
