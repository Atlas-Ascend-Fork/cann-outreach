cmake_minimum_required(VERSION 3.19.0)
project(add_custom)

# 在加载 ASC 之前设置构建目标默认值，可用 cmake -D 或命令行覆盖。
# ASCEND_SOC_SERIES 指定目标 AI 处理器系列，请替换为实际芯片（如 ascend910b）。
set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING "Target AI processor series")
# vendor_name 为算子包的厂商标识
set(vendor_name "customize" CACHE STRING "Operator package vendor")

# 查找 CANN 软件包提供的 ASC CMake modules
find_package(ASC REQUIRED)

# 声明算子包并设置编译产物形态
npu_op_package(${vendor_name}
    TYPE RUN                                       # 编译产物形态：RUN/STATIC/SHARED
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

# 添加 Host 和 Kernel 子目录进行编译
add_subdirectory(op_host)
add_subdirectory(op_kernel)
