# AddCustom 算子工程顶层 CMakeLists.txt
# 声明算子包并添加 op_host / op_kernel 子目录
cmake_minimum_required(VERSION 3.19.0)
project(AddCustom)

# 在加载 ASC 前配置构建目标。CACHE 默认值允许用 cmake -D 或 preset 覆盖。
# 目标昇腾 AI 处理器系列（Atlas A2 系列为 ascend910b），需与 Host 侧原型 AddConfig 保持一致。
if(NOT DEFINED ASCEND_COMPUTE_UNIT)
    set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING "AI processor series")
endif()
set(vendor_name "customize" CACHE STRING "Operator package vendor")

# 查找 CANN 软件包提供的 ASC CMake modules
find_package(ASC REQUIRED)

# 设置算子工程的编译产物形态
npu_op_package(${vendor_name}
    TYPE RUN                            # 编译产物形态：RUN/STATIC/SHARED
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

# 添加 Host 和核函数（Kernel）子目录进行编译
add_subdirectory(op_host)
add_subdirectory(op_kernel)
