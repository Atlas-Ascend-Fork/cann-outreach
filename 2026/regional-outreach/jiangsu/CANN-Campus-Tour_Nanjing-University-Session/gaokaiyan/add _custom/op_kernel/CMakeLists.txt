# =============================================================================
# op_kernel 侧构建配置
# 目标：使用 Ascend C 编译器（ccec）将 add_custom_kernel.cpp 编译为目标文件
#       add_custom_kernel.o。
# 说明：ccec 路径与架构相关编译选项（-mllvm / 目标 SoC）随 CANN 版本与芯片型号
#       略有差异，下方为 8.x 常见取值，可按需调整。
# =============================================================================
set(OP_NAME add_custom)

set(CANN_HOME ${ASCEND_HOME_PATH})
if(NOT CANN_HOME)
    message(FATAL_ERROR "未找到 ASCEND_HOME_PATH，请先执行 build.sh（或 source set_env.sh）")
endif()

# Ascend C 编译器路径（8.x 常见布局）
set(ASCEND_CCEC ${CANN_HOME}/tools/ascend/ccec_compiler/bin/ccec)

set(KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/${OP_NAME}_kernel.cpp)
set(KERNEL_OBJ ${CMAKE_BINARY_DIR}/op_kernel/${OP_NAME}_kernel.o)

add_custom_command(
    OUTPUT ${KERNEL_OBJ}
    COMMAND ${ASCEND_CCEC}
        -c -O2
        -I ${CMAKE_CURRENT_SOURCE_DIR}
        -I ${CMAKE_SOURCE_DIR}/op_host/include
        -I ${CANN_HOME}/include
        -o ${KERNEL_OBJ}
        ${KERNEL_SRC}
    DEPENDS ${KERNEL_SRC}
            ${CMAKE_SOURCE_DIR}/op_host/include/${OP_NAME}_tiling.h
    COMMENT "Compiling ${OP_NAME}_kernel.cpp with Ascend C compiler (ccec)"
)

add_custom_target(${OP_NAME}_kernel ALL DEPENDS ${KERNEL_OBJ})
