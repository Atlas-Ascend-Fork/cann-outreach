cmake_minimum_required(VERSION 3.16)
project(gcd123_host CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest" CACHE PATH "CANN toolkit install path")
include(${ASCEND_CANN_PACKAGE_PATH}/compiler/cmake/ops/ops_def.cmake)

file(GLOB HOST_SRC_FILES ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)

add_library(gcd123_host_obj OBJECT ${HOST_SRC_FILES})
target_include_directories(gcd123_host_obj PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/include/graph
    ${ASCEND_CANN_PACKAGE_PATH}/include/ge
    ${CMAKE_CURRENT_SOURCE_DIR}
)
target_link_libraries(gcd123_host_obj PRIVATE ops_def)
