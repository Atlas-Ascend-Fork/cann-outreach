# =============================================================================
# add_custom op_kernel 构建配置（Ascend C）
#
# 将 add_custom.asc 编译为 kernel 目标文件。
# Ascend C 内核编译依赖 CANN 工具链提供的编译选项与头文件路径。
# =============================================================================
cmake_minimum_required(VERSION 3.13)

set(CMAKE_CXX_STANDARD 17)

set(KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/add_custom.asc)

# 将 .asc 作为 C++ 源交给工具链（Ascend C 编译器由 CANN 工具链接管）
set_source_files_properties(${KERNEL_SRC} PROPERTIES LANGUAGE CXX)

# 内核包含路径：
#  - CANN Ascend C 标准头（kernel_operator.h 等）
#  - op_host 源码目录（add_custom_tiling.h）
#  - op_host 生成目录（add_custom_tiling.pb.h）
set(KERNEL_INC
    ${ASCEND_HOME_PATH}/ascendc/eta/standard/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../op_host
    ${CMAKE_BINARY_DIR}/op_host
)

add_library(add_custom_kernel OBJECT ${KERNEL_SRC})
target_include_directories(add_custom_kernel PRIVATE ${KERNEL_INC})
target_compile_options(add_custom_kernel PRIVATE
    -g -O2
    --std=c++17
    # Ascend C 内核编译选项（由 CANN Ascend C 工具链提供）
    -mllvm -asc-simt-only=true
    -mllvm -basic-enable-hoist-logictensor=true
    -D__DAV_C__CANN_BUILTIN_KERNEL__
)
