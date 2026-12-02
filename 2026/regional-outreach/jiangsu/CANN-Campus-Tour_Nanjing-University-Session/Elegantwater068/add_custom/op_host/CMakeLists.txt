# =============================================================================
# op_host 侧构建配置：生成 add_custom 算子 Host 库（.so）
# =============================================================================
cmake_minimum_required(VERSION 3.13)

# 头文件路径
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${ASCEND_AICPU_PATH}/include
    ${ASCEND_OPP_PATH}/include
    ${ASCEND_OPP_PATH}/register
)

# 源文件
set(HOST_SRC_LIST
    ${CMAKE_CURRENT_SOURCE_DIR}/src/op_def.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/src/tiling.cc
)

# 生成 Host 动态库
add_library(add_custom_host SHARED ${HOST_SRC_LIST})
set_target_properties(add_custom_host PROPERTIES OUTPUT_NAME "add_custom")

# 链接依赖（GE 公共库等）
target_link_libraries(add_custom_host PRIVATE ge_common)
