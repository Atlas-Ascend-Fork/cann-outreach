# =============================================================================
# op_kernel：AscendC Kernel（NPU 工具链编译）
#
# AscendC kernel 需由 CANN 的 NPU 编译器（npu-compiler）编译为 .o。
# 若 toolkit 中找不到编译器，CMake 只给出告警，由 build.sh 兜底提示
# （可改用 CANN 的 op_build / op-build 流程打包）。
# =============================================================================
set(KERNEL_SRC "${CMAKE_CURRENT_SOURCE_DIR}/src/inplace_rsqrt_kernel.cpp")
set(NPU_COMPILER "${ASCEND_TOOLKIT_HOME}/tools/npu-compiler/bin/npu-compiler")
set(KERNEL_OUT "${OP_PACKAGE_DIR}/inplace_rsqrt.o")
file(MAKE_DIRECTORY "${OP_PACKAGE_DIR}")

if(EXISTS "${NPU_COMPILER}")
    add_custom_command(
        OUTPUT "${KERNEL_OUT}"
        COMMAND "${NPU_COMPILER}"
                -c "${KERNEL_SRC}"
                -o "${KERNEL_OUT}"
                -I "${CMAKE_CURRENT_SOURCE_DIR}/src"
                -I "${CANN_INCLUDE}"
        DEPENDS "${KERNEL_SRC}"
        COMMENT "Compiling AscendC kernel inplace_rsqrt (NPU toolchain)"
        VERBATIM
    )
    add_custom_target(inplace_rsqrt_kernel ALL DEPENDS "${KERNEL_OUT}")
else()
    message(WARNING
        "npu-compiler 未找到: ${NPU_COMPILER}\n"
        "CMake 将不编译 kernel .o，请通过 build.sh 或 CANN 的 op_build 流程编译。")
endif()
