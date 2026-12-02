# add_custom 算子工程 —— 顶层构建配置
#
# 声明算子包并添加 op_host / op_kernel 子目录。
# CANN 软件包以 CMake modules 的形式提供 npu_op_* 系列接口
# （通过 find_package(ASC REQUIRED) 查找），用于声明算子包、
# 生成 aclnn 单算子调用代码并编译 Host 侧库和 Kernel 侧库。

cmake_minimum_required(VERSION 3.19.0)
project(AddCustom)

# 在加载 ASC 前配置构建目标。CACHE 默认值允许用 cmake -D 或 preset 覆盖。
# 注意：该变量必须与 op_host/add_custom.cpp 中 AddConfig 注册的 AI 处理器型号一致。
# 支持单个或多个取值，输入不区分大小写。
if(NOT DEFINED ASCEND_COMPUTE_UNIT)
    set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING "AI processor series")
endif()

# 算子包厂商名称，决定 run 包内 vendors/<vendor_name> 目录名
set(vendor_name "customize" CACHE STRING "Operator package vendor")

# 查找 CANN 软件包提供的 ASC CMake modules
find_package(ASC REQUIRED)

# 声明算子包：编译产物为 .run 安装包，输出到 build 目录
npu_op_package(${vendor_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

add_subdirectory(op_host)
add_subdirectory(op_kernel)
