# op_kernel：使用 CANN 核函数编译器 ccec 编译设备代码
# 参考命令（参数随 CANN 版本 / 目标芯片调整，详见 README「构建方式」）
set(CCEC_BIN "${ASCEND_HOME_PATH}/bin/ccec")

set(KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/gcd123_kernel.cpp)
set(KERNEL_OBJ ${CMAKE_CURRENT_BINARY_DIR}/gcd123_kernel.o)

add_custom_command(
    OUTPUT ${KERNEL_OBJ}
    COMMAND ${CCEC_BIN} -O2 --cce-cpu-type=ascend910b
            -I${CMAKE_CURRENT_SOURCE_DIR}
            -I${ASCEND_HOME_PATH}/kernel/operator
            ${KERNEL_SRC}
            -o ${KERNEL_OBJ}
    DEPENDS ${KERNEL_SRC}
            ${CMAKE_CURRENT_SOURCE_DIR}/gcd123_tiling.h
            ${CMAKE_CURRENT_SOURCE_DIR}/../gcd123_math.h
    COMMENT "ccec: compiling gcd123_kernel.cpp"
)

add_custom_target(gcd123_kernel ALL DEPENDS ${KERNEL_OBJ})
