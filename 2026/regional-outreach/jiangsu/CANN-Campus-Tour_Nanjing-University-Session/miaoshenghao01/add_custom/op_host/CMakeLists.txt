# Host 侧：编译算子 tiling 库 cust_optiling
cmake_minimum_required(VERSION 3.16.0)
project(ops_host_src)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

file(GLOB SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)

add_library(cust_optiling SHARED ${SOURCES})

target_include_directories(cust_optiling PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/include/graph
    ${ASCEND_CANN_PACKAGE_PATH}/include/tiling
)

target_link_directories(cust_optiling PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/lib64)

target_link_libraries(cust_optiling PRIVATE graph tiling_api register)
