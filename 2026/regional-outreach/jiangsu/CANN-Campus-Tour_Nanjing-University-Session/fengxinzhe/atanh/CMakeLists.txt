# atanh 算子构建脚本（AscendC 自定义算子）
# 依赖昇腾 CANN 开发环境（setuptools / CANN toolkit）
cmake_minimum_required(VERSION 3.16)
project(atanh_custom)

# CANN 包路径，按实际环境调整
set(CANN_ROOT "$ENV{ASCEND_HOME_PATH}" CACHE PATH "CANN install root")
if(NOT CANN_ROOT)
    set(CANN_ROOT "/usr/local/Ascend/ascend-toolkit/latest")
endif()

# 头文件搜索路径
set(INC_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${CANN_ROOT}/include
    ${CANN_ROOT}/include/tiling
    ${CANN_ROOT}/include/graph
    ${CANN_ROOT}/runtime
)

include_directories(${INC_DIRS})

# kernel 与 host 源文件
file(GLOB KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)
file(GLOB HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)

add_library(atanh_custom SHARED ${KERNEL_SRC} ${HOST_SRC})
target_compile_options(atanh_custom PRIVATE -std=c++14)
