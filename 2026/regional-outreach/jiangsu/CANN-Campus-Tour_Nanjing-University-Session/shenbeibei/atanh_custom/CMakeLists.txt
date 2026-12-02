cmake_minimum_required(VERSION 3.16)
project(AtanhCustom)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CANN 软件包路径，可由 build.sh 通过 -DCANN_PACKAGE_PATH 传入
if(NOT CANN_PACKAGE_PATH)
    set(CANN_PACKAGE_PATH /usr/local/Ascend/ascend-toolkit/latest)
endif()

include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${CANN_PACKAGE_PATH}/include
    ${CANN_PACKAGE_PATH}/include/tikcpp
    ${CANN_PACKAGE_PATH}/include/aicpu
)

link_directories(${CANN_PACKAGE_PATH}/lib64)

file(GLOB HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)
file(GLOB KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)

add_library(atanh SHARED
    ${HOST_SRC}
    ${KERNEL_SRC}
)

target_compile_options(atanh PRIVATE
    -fPIC
    -O2
    -Wno-deprecated-declarations
)

target_link_libraries(atanh PRIVATE
    -Wl,-Bdynamic
    tiling_stub
    c_sec
)

install(TARGETS atanh
        LIBRARY DESTINATION ${CMAKE_INSTALL_PREFIX}/lib)
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/op_host/
        DESTINATION ${CMAKE_INSTALL_PREFIX}/op_host
        FILES_MATCHING PATTERN "*.h")
