cmake_minimum_required(VERSION 3.19.0)
project(Relu)

# 在加载ASC前配置构建目标。CACHE默认值允许用cmake -D或preset覆盖。
# 默认构建目标为Ascend910B（Atlas A2系列）；如需切换为其他处理器系列
# （如Ascend310/Ascend910），请同步修改以下两处：
#   1. 此处ASCEND_SOC_SERIES默认值（或配置时传入 -DASCEND_SOC_SERIES=xxx）
#   2. op_host/relu.cpp 中 AddConfig(...) 的取值
if(NOT DEFINED ASCEND_COMPUTE_UNIT)
    set(ASCEND_SOC_SERIES "Ascend910B" CACHE STRING "AI processor series")
endif()
set(vendor_name "customize" CACHE STRING "Operator package vendor")

# 查找CANN软件包提供的ASC CMake modules（npu_op_* 系列接口）
find_package(ASC REQUIRED)

# 设置算子工程的编译产物形态：RUN = 生成 .run 算子安装包
npu_op_package(${vendor_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

# 添加Host侧与Kernel侧子目录进行编译
add_subdirectory(op_host)
add_subdirectory(op_kernel)
