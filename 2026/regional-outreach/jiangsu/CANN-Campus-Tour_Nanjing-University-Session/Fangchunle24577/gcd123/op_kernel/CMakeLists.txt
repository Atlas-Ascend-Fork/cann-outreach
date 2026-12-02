# Gcd123 op_kernel：用 ccec 编译 AscendC 内核
set(KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/gcd123.cpp)
set(KERNEL_OUT ${CMAKE_BINARY_DIR}/gcd123.o)

add_custom_command(
    OUTPUT ${KERNEL_OUT}
    COMMAND ${ASCEND_HOME_PATH}/bin/ccec
            ${KERNEL_SRC}
            --include=${ASCEND_HOME_PATH}/include/kernel_operator/ascendc
            --include=${ASCEND_HOME_PATH}/include
            --output=${KERNEL_OUT}
            --save-temps
    DEPENDS ${KERNEL_SRC}
    COMMENT "Compiling AscendC kernel gcd123.cpp -> gcd123.o"
)

add_custom_target(gcd123_kernel DEPENDS ${KERNEL_OUT})

# 说明：ccec 的编译选项（--save-temps、架构宏等）因 CANN 版本而异，
# 请对照安装目录下“自定义算子开发示例”的 op_kernel/CMakeLists.txt 校准。
