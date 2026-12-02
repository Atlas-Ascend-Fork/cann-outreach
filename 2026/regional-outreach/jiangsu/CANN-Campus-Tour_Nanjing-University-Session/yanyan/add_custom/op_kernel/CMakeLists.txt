# kernel 侧：通过 CANN 的 bish_tool 链接方式编译为 NPU 二进制由构建脚本统一处理，
# 此处仅聚合源文件，供算子编译框架引用。
set(KERNEL_SRCS
    ${CMAKE_CURRENT_SOURCE_DIR}/add_custom.cpp
    PARENT_SCOPE
)
