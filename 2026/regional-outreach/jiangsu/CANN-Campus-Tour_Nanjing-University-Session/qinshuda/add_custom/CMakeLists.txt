cmake_minimum_required(VERSION 3.16)
project(AtanhCustom LANGUAGES ASC CXX)
set(CMAKE_CXX_STANDARD 17)

set(CANN_PATH $ENV{ASCEND_TOOLKIT_PATH})
include_directories(${CANN_PATH}/include)
link_directories(${CANN_PATH}/lib64)

add_custom_target(atanh_kernel.asc.o
    COMMAND bisheng ${CMAKE_CURRENT_SOURCE_DIR}/atanh_kernel.asc
        -o atanh_kernel.asc.o
        --npu-arch=dav-950
        -I${CANN_PATH}/include
    DEPENDS atanh_kernel.asc
)

add_library(AtanhCustom SHARED atanh.cpp)
add_dependencies(AtanhCustom atanh_kernel.asc.o)
target_link_libraries(AtanhCustom PRIVATE ascendc_kernel)
