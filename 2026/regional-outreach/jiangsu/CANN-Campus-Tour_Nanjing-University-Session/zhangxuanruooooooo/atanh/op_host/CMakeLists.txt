cmake_minimum_required(VERSION 3.10.2)
project(atanh_tiling LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CANN toolkit路径, 可通过 -DASCEND_HOME_PATH=xxx 覆盖
if(NOT DEFINED ASCEND_HOME_PATH)
    set(ASCEND_HOME_PATH /usr/local/Ascend/ascend-toolkit/latest)
endif()

add_library(atanh_tiling SHARED atanh_tiling.cpp)
set_target_properties(atanh_tiling PROPERTIES PREFIX "lib")
set_target_properties(atanh_tiling PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/../build)

target_include_directories(atanh_tiling PRIVATE
    ${ASCEND_HOME_PATH}/include
)

target_link_libraries(atanh_tiling PRIVATE
    ${ASCEND_HOME_PATH}/lib64/libtiling_base.so
    ${ASCEND_HOME_PATH}/lib64/libregister.so
    ${ASCEND_HOME_PATH}/lib64/libopdef.so
)
