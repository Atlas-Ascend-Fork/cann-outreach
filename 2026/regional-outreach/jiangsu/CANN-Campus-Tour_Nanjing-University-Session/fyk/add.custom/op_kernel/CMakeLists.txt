# ------------------------------------------------------------------------------
# op_kernel CMake 配置：用 Ascend C 编译器编译 Kernel 目标文件
#
# 产物: add_custom.o（Ascend C 编译后的目标文件，供 op_host 打包进算子包）
# 说明:
#   - Ascend C (.cpp) 需使用 CANN 自带的 bisheng 工具链编译，不能直接用主机 gcc。
#   - 头文件包含 Kernel 框架头 (kernel_operator.h) 与 tiling 共享头
#     (add_custom_tiling.h)。
# ------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.14)

set(OP_NAME add_custom)

# CANN 工具链根目录（由 build.sh 注入）
if(NOT DEFINED ASCEND_HOME_PATH)
    set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
endif()

# bisheng 工具链中的 Ascend C 编译器
# （不同 CANN 版本路径可能略有差异，请按本机 CANN 安装路径调整）
set(BISHENG_DIR ${ASCEND_HOME_PATH}/tools/bisheng)
set(ASCENDC_COMPILER ${BISHENG_DIR}/ascendc_compiler)

# 头文件搜索路径：Kernel 框架头 + tiling 共享头 + 本目录
set(KERNEL_INC
    ${ASCEND_HOME_PATH}/ascend-toolkit/latest/x86_64-linux/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../op_host/op_tiling
    ${CMAKE_CURRENT_SOURCE_DIR}
)

# 生成 -I 编译参数
set(INC_FLAGS "")
foreach(_inc ${KERNEL_INC})
    list(APPEND INC_FLAGS "-I${_inc}")
endforeach()

# 用 Ascend C 编译器编译 kernel 目标文件
set(KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/${OP_NAME}.cpp)
set(KERNEL_OBJ ${CMAKE_CURRENT_BINARY_DIR}/${OP_NAME}.o)

add_custom_command(
    OUTPUT  ${KERNEL_OBJ}
    COMMAND ${ASCENDC_COMPILER}
            -c ${KERNEL_SRC}
            -o ${KERNEL_OBJ}
            ${INC_FLAGS}
    DEPENDS ${KERNEL_SRC}
    COMMENT "Compiling Ascend C kernel: ${OP_NAME}.cpp"
)

# 汇总目标：保证 make 时 kernel 目标文件被生成
add_custom_target(${OP_NAME}_kernel ALL DEPENDS ${KERNEL_OBJ})
