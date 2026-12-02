# Relu 算子工程顶层构建配置
#
# 编译流程（在工程根目录执行）：
#   cmake -S . -B build -DASCEND_SOC_SERIES=ascend910b -DASCEND_CANN_PACKAGE_PATH=<CANN安装路径>
#   cmake --build build --target binary package
#
# 产物：build/custom_opp_<os>_<arch>.run 算子安装包

cmake_minimum_required(VERSION 3.19.0)
project(relu_op CXX)

# 1. 在加载 ASC 前设置构建目标（AI 处理器系列）与厂商名称
#    CACHE 形式允许命令行 -D 或 preset 传入同名值覆盖
set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING "AI processor series")
set(vendor_name "customize" CACHE STRING "Operator package vendor")

# 优先从环境变量 ASCEND_HOME_PATH 获取 CANN 工具包路径
if(DEFINED ENV{ASCEND_HOME_PATH} AND NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_HOME_PATH})
endif()

# 查找 CANN 软件包提供的 CMake modules（npu_op_* 系列函数）
find_package(ASC REQUIRED)

# 2. 设置算子工程编译产物形态：RUN 生成算子安装包 custom_opp_<os>_<arch>.run
set(package_name ${vendor_name})
npu_op_package(${package_name}
    TYPE RUN
    CONFIG
        ENABLE_SOURCE_PACKAGE True   # 将核函数源码打包
        ENABLE_BINARY_PACKAGE True   # 编译核函数二进制
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

# 3. 添加 Host 侧和 Kernel 侧子目录进行编译
#    注意：op_host 必须先配置（npu_op_code_gen 的生成产物是 kernel 源码声明的前提）
add_subdirectory(op_host)
add_subdirectory(op_kernel)
