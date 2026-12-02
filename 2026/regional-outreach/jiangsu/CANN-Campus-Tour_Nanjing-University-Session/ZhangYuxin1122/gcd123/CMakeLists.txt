cmake_minimum_required(VERSION 3.19.0)
project(Gcd123)

# -------------------------------------------------------------------------
# 构建目标（AI 处理器系列）。使用前请修改为实际芯片系列，
# 如 ascend910b / ascend910_93 / ascend310p 等。
# 注意：该取值必须与 op_host/gcd123.cpp 中 AddConfig 的取值保持一致。
# 也可命令行覆盖：cmake -DASCEND_SOC_SERIES=ascend910b
# -------------------------------------------------------------------------
if(NOT DEFINED ASCEND_COMPUTE_UNIT)
    set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING "AI processor series")
endif()
set(vendor_name "customize" CACHE STRING "Operator package vendor")

# 查找 CANN 软件包提供的 ASC CMake modules
# （需先 source CANN 环境变量，例如 source /usr/local/Ascend/cann/set_env.sh）
find_package(ASC REQUIRED)

# 定义算子包：TYPE RUN 生成 .run 安装包
npu_op_package(${vendor_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

# 编译 Host 侧与核函数侧子目录
add_subdirectory(op_host)
add_subdirectory(op_kernel)
