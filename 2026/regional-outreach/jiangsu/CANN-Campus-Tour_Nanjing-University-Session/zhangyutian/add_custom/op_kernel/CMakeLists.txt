cmake_minimum_required(VERSION 3.13)
project(add_custom_kernel CXX)

# ------------------------------------------------------------
# 设备核（Ascend C）
#
# 说明：
#   生产流程中，设备核由 ATC / 算子开发工具链根据 op_graph JSON
#   中的 kernel.msnp.select.src_path 自动调用 AscendC 编译器（ccec）
#   编译为核函数二进制（.o / kernel 包），无需此处手动编译。
#
#   本 CMake 仅用于「独立编译验证」：当环境中存在 CANN 提供的
#   AscendC 编译器时，可单独编译设备核 .o 以提前暴露语法/链接错误。
#   若未配置 AscendC 编译器，请忽略此目标的编译失败（生产构建不受影响）。
# ------------------------------------------------------------
set(ASCENDC_KERNEL_INCLUDE
    ${ASCEND_INSTALL_PATH}/include
    ${ASCEND_INSTALL_PATH}/include/acl
    ${ASCEND_INSTALL_PATH}/include/acl/op
    ${ASCEND_INSTALL_PATH}/tools/ascendc/ascendc_kernel/include
)

include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${ASCENDC_KERNEL_INCLUDE}
)

add_library(add_custom_kt SHARED add_custom.cpp)

# AscendC 设备核编译参数（需在 AscendC 编译器环境下生效）
target_compile_options(add_custom_kt PRIVATE
    -x c++
    -D__DAV_C__
    -mstrict-align
)

set_target_properties(add_custom_kt PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/kernel_lib"
)
