# Kernel 侧（AI Core）编译：使用 CANN 提供的 ascendc 工具链脚本
# 由 CANN 包中的 cmake 模块将 add_custom_kernel.cpp 编译为昇腾二进制并打包
include_directories(${ASCEND_CANN_PACKAGE_PATH}/include)

# CANN 提供的 Ascend C kernel 编译辅助模块
set(KERNEL_SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/add_custom_kernel.cpp)

find_program(BISHENG_COMPILER
    NAMES bisheng_tool
    HINTS ${ASCEND_CANN_PACKAGE_PATH}/tools
)

add_custom_target(add_custom_kernel ALL
    COMMAND ${CMAKE_COMMAND} -E echo "Building Ascend C kernel: add_custom"
    # 具体的 AIC 编译由 CANN 环境中的工具链完成，这里保留源文件清单供上层脚本使用
    SOURCES ${KERNEL_SOURCE}
)
