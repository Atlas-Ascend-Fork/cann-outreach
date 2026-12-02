# atanh 算子 —— op_kernel 侧构建
#
# 使用 CANN Ascend C 算子编译器 (asc_opc) 编译 kernel。
# asc_opc 需要算子定义 (def)、注册信息 (json)、tiling 库与 kernel 源码，
# 产出 <op>_kernel.so 及配套的 .o 产物。

set(OP_NAME atanh)

find_program(ASC_OPC_BIN
    NAMES asc_opc
    HINTS
        ${ASCEND_HOME}/tools/ascendc/cec
        ${ASCEND_HOME}/tools
    DOC "Path to the CANN Ascend C operator compiler (asc_opc)"
)

set(KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/${OP_NAME}_kernel.cpp)
set(KERNEL_OUT ${CMAKE_BINARY_DIR}/${OP_NAME}_kernel.so)

add_custom_command(
    OUTPUT ${KERNEL_OUT}
    COMMAND ${ASC_OPC_BIN}
        --opdef ${CMAKE_BINARY_DIR}/${OP_NAME}.def
        --opinfo ${CMAKE_BINARY_DIR}/${OP_NAME}.json
        --tiling ${CMAKE_BINARY_DIR}/lib${OP_NAME}_host.so
        --srcs ${KERNEL_SRC}
        --inc ${CANN_ASCENDC_INCLUDE}
        --opname ${OP_NAME}
        --outpath ${CMAKE_BINARY_DIR}
    DEPENDS ${KERNEL_SRC} ${OP_NAME}_host
    COMMENT "Compiling ${OP_NAME} kernel with asc_opc"
    VERBATIM
)

add_custom_target(${OP_NAME}_kernel ALL
    DEPENDS ${KERNEL_OUT}
)

message(STATUS "op_kernel: ${OP_NAME}_kernel target configured.")
