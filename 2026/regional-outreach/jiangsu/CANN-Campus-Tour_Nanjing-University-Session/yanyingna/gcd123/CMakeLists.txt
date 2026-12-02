# gcd123 算子工程 CMake 构建配置
cmake_minimum_required(VERSION 3.16.0)
project(gcd123)

if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    message(WARNING "ASCEND_CANN_PACKAGE_PATH 未指定，使用默认路径: ${ASCEND_CANN_PACKAGE_PATH}")
endif()

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(BUILD_DIR ${CMAKE_CURRENT_LIST_DIR}/build_out)

# Host 侧源文件
file(GLOB_RECURSE OP_HOST_SRC ${CMAKE_CURRENT_LIST_DIR}/op_host/*.cpp)
# Kernel 侧源文件
file(GLOB_RECURSE OP_KERNEL_SRC ${CMAKE_CURRENT_LIST_DIR}/op_kernel/*.cpp)

# ---------------- Host 侧库 ----------------
add_library(gcd123_host SHARED ${OP_HOST_SRC})
target_include_directories(gcd123_host PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/op_host
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/include/graph
    ${ASCEND_CANN_PACKAGE_PATH}/include/ge
)
target_link_directories(gcd123_host PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/lib64
    ${ASCEND_CANN_PACKAGE_PATH}/lib64/stub
)
target_link_libraries(gcd123_host PRIVATE
    ascend_graph
    register
    tiling_stub
    c_sec
)

# ---------------- Kernel 侧（由 CANN 映射工具或编译选项处理） ----------------
add_library(gcd123_kernel SHARED ${OP_KERNEL_SRC})
target_include_directories(gcd123_kernel PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/op_kernel
    ${ASCEND_CANN_PACKAGE_PATH}/include
)
target_link_directories(gcd123_kernel PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/lib64)
target_link_libraries(gcd123_kernel PRIVATE ascendcl c_sec)

# ---------------- 输出整理 ----------------
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${BUILD_DIR}/lib)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${BUILD_DIR}/lib)
set_target_properties(gcd123_host gcd123_kernel PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${BUILD_DIR}/lib)

install(DIRECTORY ${CMAKE_CURRENT_LIST_DIR}/op_host
    DESTINATION ${BUILD_DIR}/generated FILES_MATCHING PATTERN "*.h")
install(FILES ${CMAKE_CURRENT_LIST_DIR}/op_kernel/gcd123.cpp
    DESTINATION ${BUILD_DIR}/generated/op_kernel)
