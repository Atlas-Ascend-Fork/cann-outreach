cmake_minimum_required(VERSION 3.16)
project(relu_custom)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CANN Toolkit 安装路径，按实际环境修改
set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest" CACHE PATH "CANN toolkit path")

if(NOT EXISTS ${ASCEND_CANN_PACKAGE_PATH})
    message(FATAL_ERROR "CANN package path not found: ${ASCEND_CANN_PACKAGE_PATH}, 请修改 ASCEND_CANN_PACKAGE_PATH")
endif()

file(GLOB HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)
file(GLOB KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)

include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/include/tiling
    ${ASCEND_CANN_PACKAGE_PATH}/include/graph
    ${ASCEND_CANN_PACKAGE_PATH}/include/register
)

link_directories(${ASCEND_CANN_PACKAGE_PATH}/lib64 ${ASCEND_CANN_PACKAGE_PATH}/runtime/lib64/stub)

# host 侧动态库（算子注册与 tiling）
add_library(relu_custom SHARED ${HOST_SRC})
target_compile_options(relu_custom PRIVATE -fvisibility=hidden -Wno-deprecated-declarations)
target_link_libraries(relu_custom PRIVATE register graphascendc tiling_opapi ascendcl)

install(TARGETS relu_custom LIBRARY DESTINATION .)
