# ============================================================================
# op_kernel 构建配置
#
# 使用 CANN 提供的 AscendC 编译器(ascendc)编译算子 Kernel(gcd123.h),
# 生成 AI Core 算子二进制: <OP_KERNEL_DIR>/<OP_NAME>_kernel.bin
#
# 前置条件: 已 source CANN 的 set_env.sh, ascendc 编译器位于 PATH 中。
# ============================================================================

find_program(ASCENDC_COMPILER NAMES ascendc)
if(NOT ASCENDC_COMPILER)
    message(FATAL_ERROR
        "未找到 AscendC 编译器(ascendc)。请先执行: source ${ASCEND_HOME_PATH}/set_env.sh 后再构建。")
endif()

file(MAKE_DIRECTORY ${OP_KERNEL_DIR})

add_custom_command(
    OUTPUT ${OP_KERNEL_DIR}/${OP_NAME}_kernel.bin
    COMMAND ${ASCENDC_COMPILER}
            --xpu ${SOC_VERSION}
            -g -O2
            --std=c++14
            -x c++
            -I${CMAKE_CURRENT_SOURCE_DIR}
            -I${CMAKE_CURRENT_SOURCE_DIR}/../op_host
            -I${ASCEND_HOME_PATH}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/${OP_NAME}.h
            -o ${OP_KERNEL_DIR}/${OP_NAME}_kernel.bin
    DEPENDS
        ${CMAKE_CURRENT_SOURCE_DIR}/${OP_NAME}.h
        ${CMAKE_CURRENT_SOURCE_DIR}/../op_host/${OP_NAME}_tiling.h
    COMMENT "ascendc: 编译算子 Kernel, 生成 ${OP_NAME}_kernel.bin (soc=${SOC_VERSION})"
    VERBATIM
)

add_custom_target(${OP_NAME}_kernel DEPENDS ${OP_KERNEL_DIR}/${OP_NAME}_kernel.bin)
