# AddCustom 算子工程顶层 CMakeLists.txt
#
# 构建目标说明：
# 本示例使用占位符 "ascendxxx" 作为 AI 处理器系列，实际使用时请替换为目标型号
# （例如 ascend910b、ascend310p 等），并同步修改 op_host/add_custom.cpp 中
# AddConfig("ascendxxx") 的取值。
cmake_minimum_required(VERSION 3.16.0)
project(add_custom)

# 查找 CANN 提供的 ASC CMake modules（需设置 ASCEND_TOOLKIT_HOME 或 source set_env.sh）
find_package(ASC REQUIRED)

# 设置算子包厂商名（编译产物路径会包含此名称）
set(vendor_name "customize" CACHE STRING "Operator package vendor")

# 声明算子包并生成构建规则
npu_op_package(${vendor_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

# 添加 Host 侧与 Kernel 侧子目录
add_subdirectory(op_host)
add_subdirectory(op_kernel)