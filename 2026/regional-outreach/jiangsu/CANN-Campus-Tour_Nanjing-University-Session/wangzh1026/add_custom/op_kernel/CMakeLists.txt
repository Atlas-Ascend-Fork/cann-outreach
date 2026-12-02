# add_custom Kernel 侧 CMake 配置
cmake_minimum_required(VERSION 3.13)

# Ascend C 编译器（依赖实际 CANN 安装位置）
set(ASCENDC_CC ${ASCEND_HOME}/tools/ascendc/ascendc-cc)

# Kernel 源文件
set(KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/add_custom.cpp)

# 目标 SoC 版本（由顶层传入）
if (NOT DEFINED SOC_VERSION)
    set(SOC_VERSION "Ascend910B")
endif ()

# 编译 Kernel 为 cubin
add_custom_command(
    OUTPUT ${CMAKE_BINARY_DIR}/op_kernel/add_custom.cubin
    COMMAND ${ASCENDC_CC} -c ${KERNEL_SRC}
            -o ${CMAKE_BINARY_DIR}/op_kernel/add_custom.cubin
            --soc=${SOC_VERSION}
            -I ${CMAKE_CURRENT_SOURCE_DIR}/../op_host/include
    DEPENDS ${KERNEL_SRC}
    COMMENT "Compiling add_custom kernel to cubin (soc=${SOC_VERSION})"
)

add_custom_target(add_custom_kernel ALL
    DEPENDS ${CMAKE_BINARY_DIR}/op_kernel/add_custom.cubin
)
