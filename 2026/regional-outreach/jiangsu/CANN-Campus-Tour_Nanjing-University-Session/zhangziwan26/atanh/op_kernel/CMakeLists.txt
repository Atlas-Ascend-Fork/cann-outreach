# op_kernel/CMakeLists.txt
#
# 构建 atanh 算子的 Kernel 侧 .o 文件。
# AscendC 核函数使用 CANN 提供的 AscendC 工具链（aicpu 编译器）编译，
# 产物为每个核函数一个 .o 文件（如 atanh_kernel.o），
# 与 op_host 的共享库一起被框架加载。

set(ATANH_KERNEL_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/atanh_kernel.cpp
)

# 使用 CANN 的 AscendC 编译器编译核函数
add_custom_command(
    OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/atanh_kernel.o
    COMMAND ${CANN_ASCENDC_COMPILER}
        ${ATANH_KERNEL_SOURCES}
        --soc ${CANN_SOC_VERSION}
        --save-temps
        -I ${CMAKE_CURRENT_SOURCE_DIR}/..
        -I ${CANN_PACKAGE_PATH}/include
        -I ${CANN_PACKAGE_PATH}/include/kernel_operator
        -o ${CMAKE_CURRENT_BINARY_DIR}/atanh_kernel.o
    DEPENDS ${ATANH_KERNEL_SOURCES}
    COMMENT "Compiling atanh kernel (AscendC) -> ${CANN_SOC_VERSION}"
    VERBATIM
)

add_custom_target(atanh_kernel ALL
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/atanh_kernel.o
)

# 安装：Kernel 的 .o 放到 CANN custom 算子 kernel 目录
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/atanh_kernel.o
    DESTINATION kernel/atanh
)
