cmake_minimum_required(VERSION 3.16)
project(atanh2)

set(CMAKE_BUILD_TYPE "Release")
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_FLAGS_RELEASE "-O2")

if(NOT DEFINED ENV{ASCEND_HOME_PATH} AND NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
else()
    set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_HOME_PATH})
endif()

include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ASCEND_CANN_PACKAGE_PATH}/include
)
link_directories(${ASCEND_CANN_PACKAGE_PATH}/lib64)

# host side: op registration + tiling, compiled with host g++
file(GLOB HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)
add_library(atanh2_host SHARED ${HOST_SRC})
target_compile_options(atanh2_host PRIVATE -Wno-deprecated-declarations)
target_link_libraries(atanh2_host PRIVATE
    graph
    register
    tiling_api
    ascendcl
)

# device side: kernel, requires ccec in PATH (source setenv.bash first)
file(GLOB KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)
add_library(atanh2_kernel SHARED ${KERNEL_SRC})
target_compile_options(atanh2_kernel PRIVATE
    -x cce
    -std=c++17
    --cce-auto-glob
    -Wno-deprecated-declarations
)
target_link_options(atanh2_kernel PRIVATE -x cce)

install(TARGETS atanh2_host atanh2_kernel
        LIBRARY DESTINATION ${PROJECT_NAME})
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/op_host/atanh2_tiling.h
        DESTINATION ${PROJECT_NAME}/include)
