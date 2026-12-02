cmake_minimum_required(VERSION 3.19.0)
project(Relu)

# 构建目标：AI 处理器系列。必须与 op_host/relu.cpp 中 AddConfig 的取值一致。
# 常用取值：Ascend310 / Ascend310P / Ascend910B / Ascend910B3 / Ascend910C 等，
# 请对照板卡型号修改；也可在 cmake 时用 -DASCEND_SOC_SERIES=xxx 覆盖
if(NOT DEFINED ASCEND_COMPUTE_UNIT)
    set(ASCEND_SOC_SERIES "Ascend910B" CACHE STRING "AI processor series")
endif()
set(vendor_name "customize" CACHE STRING "Operator package vendor")

# 查找 CANN 软件包提供的 ASC CMake modules
find_package(ASC REQUIRED)

npu_op_package(${vendor_name}
    TYPE RUN                           # 编译产物形态：RUN/STATIC/SHARED
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

add_subdirectory(op_host)
add_subdirectory(op_kernel)
