# ---------------------------------------------------------------------------
# op_kernel/CMakeLists.txt
#
# Kernel 侧构建: 用 CANN 的 opc（Ascend C 编译器前端）将 add_custom.cpp
# 编译为 AI Core 可执行的算子二进制（.o）。
#
# 编译命令与官方 msopgen 工程保持一致:
#   opc --main_func=<kernel 入口名> --soc_version=<SoC> --output=<输出目录> ...
# 其中 main_func 必须与 op_kernel/add_custom.cpp 中
# `extern "C" __global__ __aicore__ void add_custom(...)` 的函数名一致。
#
# 依赖 CANN 开发环境（ASCEND_CANN_PACKAGE_PATH）, 无 CANN 时自动跳过。
# ---------------------------------------------------------------------------

set(OP_NAME add_custom)
set(KERNEL_ENTRY add_custom)

# CANN 安装路径: 顶层 CMakeLists.txt 已探测并缓存, 此处仅做兜底。
if (NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    if (DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}")
    else()
        set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    endif()
endif()

# opc 编译器（CANN 8.x: <CANN>/compiler/ccec_compiler/bin/opc）。
find_program(OPC_COMPILER
    NAMES opc
    PATHS "${ASCEND_CANN_PACKAGE_PATH}/compiler/ccec_compiler/bin"
          "${ASCEND_CANN_PACKAGE_PATH}/bin"
    DOC "Ascend C compiler frontend (opc)"
)

if (NOT OPC_COMPILER)
    message(WARNING
        "opc not found under ${ASCEND_CANN_PACKAGE_PATH}; "
        "kernel binary compilation will be SKIPPED. "
        "Set ASCEND_CANN_PACKAGE_PATH to a valid CANN toolkit to build the kernel.")
    return()
endif()

# 算子二进制输出目录（模拟官方包内 op_impl/ai_core/tbe/kimpl 布局）。
set(KERNEL_BIN_DIR ${CMAKE_BINARY_DIR}/op_kernel/kimpl/${ASCEND_COMPUTE_UNIT})
file(MAKE_DIRECTORY ${KERNEL_BIN_DIR})

add_custom_command(
    OUTPUT ${KERNEL_BIN_DIR}/${OP_NAME}.o
    COMMAND ${CMAKE_COMMAND} -E env
            ASCEND_CUSTOM_OPP_PATH=${CMAKE_BINARY_DIR}
            ${OPC_COMPILER}
            --main_func=${KERNEL_ENTRY}
            --soc_version=${ASCEND_COMPUTE_UNIT}
            --output=${KERNEL_BIN_DIR}
            --impl_mode=high_performance,optional
            --simplified_key_mode=0
            --op_mode=dynamic
            --kernel-src=${CMAKE_CURRENT_SOURCE_DIR}/${OP_NAME}.cpp
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${OP_NAME}.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/../op_host/${OP_NAME}_tiling.h
    COMMENT "Compiling ${OP_NAME} kernel (Ascend C) for ${ASCEND_COMPUTE_UNIT}"
    VERBATIM
)

add_custom_target(${OP_NAME}_kernel ALL DEPENDS ${KERNEL_BIN_DIR}/${OP_NAME}.o)