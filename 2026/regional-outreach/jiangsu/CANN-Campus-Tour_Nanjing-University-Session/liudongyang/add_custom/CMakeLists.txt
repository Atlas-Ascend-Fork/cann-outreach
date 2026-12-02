cmake_minimum_required(VERSION 3.19.0)
project(AddCustom)

# ---------------------------------------------------------------------------
# 构建目标配置
# ---------------------------------------------------------------------------
# ASCEND_SOC_SERIES：构建目标（AI 处理器系列），取值需与 op_host/add_custom.cpp
#   中 OpDef 的 AddConfig(...) 保持一致。
# 默认使用 ascend910b（Atlas A2 训练系列，Ascend 910B）。
# 按实际硬件替换，例如：ascend910a / ascend310p1 等。
# 用 CACHE 设置默认值，允许用 cmake -DASCEND_SOC_SERIES=<target> 或 preset 覆盖。
if(NOT DEFINED ASCEND_COMPUTE_UNIT)
    set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING "AI processor series")
endif()

# vendor_name：算子包所属厂商名，决定安装目录 vendors/<vendor_name>。
set(vendor_name "customize" CACHE STRING "Operator package vendor")

# 查找 CANN 软件包提供的 ASC CMake modules（npu_op_* 系列接口）。
find_package(ASC REQUIRED)

# ---------------------------------------------------------------------------
# 声明算子包
# ---------------------------------------------------------------------------
# TYPE RUN：生成 .run 格式的算子安装包，用于部署。
npu_op_package(${vendor_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

# 添加 Host 侧与核函数（Kernel）侧子目录
add_subdirectory(op_host)
add_subdirectory(op_kernel)
