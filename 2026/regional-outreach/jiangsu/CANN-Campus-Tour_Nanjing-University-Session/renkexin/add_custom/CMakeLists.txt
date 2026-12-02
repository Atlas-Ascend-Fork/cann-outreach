# =============================================================================
# add_custom 算子 —— 顶层 CMake 构建配置
#
# 作用：
#   1. 声明构建目标（AI 处理器系列 ASCEND_SOC_SERIES）与算子包厂商名（vendor_name）。
#   2. find_package(ASC) 加载 CANN 软件包提供的 npu_op_* CMake 接口。
#   3. npu_op_package 声明算子包形态（RUN：生成算子 run 包，便于部署/单测调用）。
#   4. add_subdirectory 加载 op_host / op_kernel 子目录完成 Host、Kernel 编译。
#
# 由 build.sh 调用，等价手动命令：
#   cmake -S . -B build -DASCEND_SOC_SERIES=ascend910b -DCMAKE_BUILD_TYPE=Release
#   cmake --build build -j
# =============================================================================
cmake_minimum_required(VERSION 3.19.0)
project(add_custom)

# 构建目标（AI 处理器系列）。可用 cmake -DASCEND_SOC_SERIES=<series> 覆盖。
# 注意：必须与 op_host/add_custom.cpp 中 AICore().AddConfig("<series>") 的字符串一致。
set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING "AI processor series")

# 算子包厂商名，用于区分不同厂商的算子包；op_host/op_kernel 均引用该变量。
set(vendor_name "customize" CACHE STRING "Operator package vendor")

# 查找 CANN 软件包提供的 ASC CMake modules（npu_op_package / npu_op_code_gen /
# npu_op_library / npu_op_kernel_* / npu_op_package_add 等接口）。
find_package(ASC REQUIRED)

# 声明算子包：
#   TYPE RUN        编译产物形态为 run 包（其他可选 SHARED / STATIC）
#   INSTALL_PATH    算子包安装位置（此处为构建目录）
npu_op_package(${vendor_name}
    TYPE RUN
    CONFIG
    INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

# 添加 Host 侧与核函数（Kernel）侧子目录进行编译
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/op_host)
    add_subdirectory(op_host)
endif()
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel)
    add_subdirectory(op_kernel)
endif()
