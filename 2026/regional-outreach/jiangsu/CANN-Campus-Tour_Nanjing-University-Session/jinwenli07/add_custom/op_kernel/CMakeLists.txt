# =============================================================================
# add_custom Kernel 侧构建配置
#
# 使用 CANN 内置 Ascend C 编译器（bisheng）将 add_custom_kernel.cpp
# 编译为 add_custom_kernel.o。
#
# 注意：
#   - bisheng 编译器路径位于 ${ASCEND_HOME}/tools/bisheng/bin/bisheng
#   - Kernel 侧需要 -x npu 指定 NPU 目标，并包含 Ascend C 头文件
# =============================================================================

# -----------------------------------------------------------------------------
# 定位 Ascend C 编译器（bisheng）
# -----------------------------------------------------------------------------
find_program(
    ASCENDC_COMPILER
    NAMES bisheng
    PATHS
        ${ASCEND_HOME}/tools/bisheng/bin
        ${ASCEND_HOME}/bin
    NO_DEFAULT_PATH
)

if(NOT ASCENDC_COMPILER)
    message(WARNING
        "bisheng compiler not found under ${ASCEND_HOME}.\n"
        "Kernel compilation will be skipped. Please make sure CANN is fully installed.")
endif()

# -----------------------------------------------------------------------------
# 编译 Kernel
# -----------------------------------------------------------------------------
set(KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/add_custom_kernel.cpp)
set(KERNEL_OBJ ${CMAKE_CURRENT_BINARY_DIR}/add_custom_kernel.o)

if(ASCENDC_COMPILER)
    add_custom_command(
        OUTPUT ${KERNEL_OBJ}
        COMMAND ${ASCENDC_COMPILER}
            -x npu
            -c ${KERNEL_SRC}
            -o ${KERNEL_OBJ}
            -I ${CMAKE_CURRENT_SOURCE_DIR}/../op_host
            -I ${ASCEND_HOME}/include
            -I ${ASCEND_HOME}/include/kernel_operator
            --std=c++17
            -O2
        DEPENDS ${KERNEL_SRC}
        COMMENT "Compiling Ascend C kernel add_custom_kernel.cpp -> add_custom_kernel.o"
        VERBATIM
    )

    add_custom_target(add_custom_kernel ALL DEPENDS ${KERNEL_OBJ})
else()
    # 未找到编译器时仍创建目标，保证顶层依赖不报错（产物缺失由 build.sh 检测）
    add_custom_target(add_custom_kernel)
endif()
