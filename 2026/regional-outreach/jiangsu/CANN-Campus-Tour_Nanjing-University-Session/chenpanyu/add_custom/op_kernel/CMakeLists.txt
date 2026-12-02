# ============================================================================
# op_kernel 子工程：编译 Kernel 侧算子代码
#
# 流程：
#   1. 使用 CANN 提供的 Ascend C 算子编译工具 ccec 将源码编译为设备对象文件；
#   2. 将对象文件链接为动态库（由 AI Core 运行时加载执行）。
#
# 产物：
#   ${OP_KERNEL_OUTPUT_DIR}/add_custom_kernel.o（设备对象文件）
#   ${OP_KERNEL_OUTPUT_DIR}/libadd_custom_kernel.so（Kernel 动态库）
# ============================================================================

set(OP_KERNEL_LIB_NAME add_custom_kernel)

# ccec：CANN 提供的 Ascend C 算子编译工具
set(CCEC_BIN ${ASCEND_HOME_PATH}/tools/ccec)
# Ascend C 头文件目录（kernel_operator.h 等）
set(ASCENDC_INCLUDE ${ASCEND_HOME_PATH}/tools/ascendc/include)

set(KERNEL_OBJ ${OP_KERNEL_OUTPUT_DIR}/add_custom_kernel.o)

# 依赖的输入文件
set(KERNEL_SRCS
    ${CMAKE_CURRENT_SOURCE_DIR}/add_custom_kernel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../op_host/add_custom_tiling.h
)

# 步骤 1：ccec 编译生成设备对象文件
add_custom_command(
    OUTPUT ${KERNEL_OBJ}
    COMMAND ${CCEC_BIN}
            -x op
            --std=c++17
            -o ${KERNEL_OBJ}
            ${CMAKE_CURRENT_SOURCE_DIR}/add_custom_kernel.cpp
            -I${ASCENDC_INCLUDE}
            -I${CMAKE_CURRENT_SOURCE_DIR}/../op_host
    DEPENDS ${KERNEL_SRCS}
    COMMENT "Compiling add_custom kernel (Ascend C) with ccec"
    VERBATIM
)

# 对象文件目标（便于单独触发/追踪）
add_custom_target(add_custom_kernel_obj DEPENDS ${KERNEL_OBJ})

# 步骤 2：链接为动态库
add_library(${OP_KERNEL_LIB_NAME} SHARED ${KERNEL_OBJ})
set_target_properties(${OP_KERNEL_LIB_NAME} PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${OP_KERNEL_OUTPUT_DIR}
)
