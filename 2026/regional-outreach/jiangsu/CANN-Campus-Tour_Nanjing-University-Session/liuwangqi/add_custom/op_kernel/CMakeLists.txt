# Copyright (c) 2026 Huawei Technologies Co., Ltd.
#
# add_custom op_kernel 构建配置：
#   以 AscendC 语言模式将 kernel 编译为 add_custom.o

set(OP_NAME add_custom)

# kernel 依赖的头文件目录（kernel 与 host 共用 tiling 头文件）
include_directories(
    ${CMAKE_SOURCE_DIR}/op_host/include
    ${ASCEND_HOME_PATH}/tools/ascendc/include
    ${ASCEND_HOME_PATH}/tools/ascendc/impl
)

add_library(${OP_NAME}_kernel OBJECT ${CMAKE_CURRENT_SOURCE_DIR}/${OP_NAME}_kernel.cpp)
set_target_properties(${OP_NAME}_kernel PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    COMPILE_OPTIONS "-x;AscendC;-std=c++17;-fPIC;-O2"
)

# 将 kernel 产物收集到 build/kernels
add_custom_command(TARGET ${OP_NAME}_kernel POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/kernels
    COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_OBJECTS:${OP_NAME}_kernel>
            ${CMAKE_BINARY_DIR}/kernels/${OP_NAME}.o
    COMMENT "Collect kernel object for ${OP_NAME}"
)
