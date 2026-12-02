cmake_minimum_required(VERSION 3.18)
project(ReluOp)
set(CMAKE_CXX_STANDARD 17)
set(ASCEND_TOOLCHAIN $ENV{ASCEND_TOOLCHAIN})

include_directories(
    ${ASCEND_TOOLCHAIN}/include
    ./op_host
)

add_library(relu_op_host SHARED op_host/relu_op.cpp)
target_link_libraries(relu_op_host PRIVATE register)