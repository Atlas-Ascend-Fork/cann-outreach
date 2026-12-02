# atanh 自定义算子 Kernel 侧构建配置
# 说明：Kernel 代码由 AscendC 编译器（bisheng）编译，
# 此处 CMake 目标用于统一管理源码、头文件路径与产物输出目录。
add_library(atanh_custom_kernel SHARED
    ${CMAKE_CURRENT_SOURCE_DIR}/atanh_custom.cpp)

target_include_directories(atanh_custom_kernel PRIVATE
    ${CANN_INCLUDE}
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/op_host)

set_target_properties(atanh_custom_kernel PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/output)
