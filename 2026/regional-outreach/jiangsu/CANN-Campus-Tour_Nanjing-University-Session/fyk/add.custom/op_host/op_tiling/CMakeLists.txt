# ------------------------------------------------------------------------------
# op_tiling CMake 配置：编译 Host 侧 tiling 动态库
# ------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.14)

set(OP_NAME add_custom)

# tiling 头文件目录（供 Kernel 侧共享引用）
set(TILING_INC_DIR ${CMAKE_CURRENT_SOURCE_DIR})

# 编译 tiling 动态库
add_library(${OP_NAME}_tiling SHARED add_custom_tiling.cpp)

# 引入 CANN tiling 头文件
include_directories(
    ${ASCEND_HOME_PATH}/ascend-toolkit/latest/x86_64-linux/include
    ${TILING_INC_DIR}
)

# 链接 CANN tiling 运行时
target_link_libraries(${OP_NAME}_tiling
    ${ASCEND_HOME_PATH}/ascend-toolkit/latest/x86_64-linux/lib64/libtiling_base.so
)

# 输出到统一 build 目录
set_target_properties(${OP_NAME}_tiling PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/op_host/lib64
)
