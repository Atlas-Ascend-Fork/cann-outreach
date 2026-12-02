cmake_minimum_required(VERSION 3.16)
project(gcd123)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CANN 包路径可由 build.sh 或 -DASCEND_CANN_PACKAGE_PATH=<path> 传入
set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest" CACHE PATH "CANN toolkit install path")

add_subdirectory(op_host)
add_subdirectory(op_kernel)

install(DIRECTORY ${CMAKE_SOURCE_DIR}/op_host
        DESTINATION ${CMAKE_INSTALL_PREFIX}/gcd123
        FILES_MATCHING PATTERN "*.h")
install(DIRECTORY ${CMAKE_SOURCE_DIR}/op_kernel
        DESTINATION ${CMAKE_INSTALL_PREFIX}/gcd123
        FILES_MATCHING PATTERN "*.cpp")
