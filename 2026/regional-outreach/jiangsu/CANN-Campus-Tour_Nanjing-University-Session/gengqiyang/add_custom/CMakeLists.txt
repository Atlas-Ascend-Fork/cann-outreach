# =============================================================================
# add_custom 算子工程 —— 顶层 CMakeLists.txt
#
# 功能：
#   1. 声明构建目标（ASCEND_SOC_SERIES）与算子包（npu_op_package）；
#   2. 加载 CANN 软件包提供的 ASC CMake modules（npu_op_* 系列接口）；
#   3. 添加 op_host / op_kernel 子目录进行编译。
#
# 注意：ASCEND_SOC_SERIES 必须与 op_host/add_custom.cpp 中 AddConfig 的取值保持一致，
#       请按实际 AI 处理器硬件修改（默认 ascend910b）。
# =============================================================================
cmake_minimum_required(VERSION 3.19.0)
project(AddCustom)

# 在加载 ASC 前配置构建目标。CACHE 默认值允许用 cmake -D 或 preset 覆盖。
if(NOT DEFINED ASCEND_COMPUTE_UNIT)
    set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING "AI processor series")
endif()
set(vendor_name "customize" CACHE STRING "Operator package vendor")

# 查找 CANN 软件包提供的 ASC CMake modules
find_package(ASC REQUIRED)

# 声明算子包，设置编译产物形态
npu_op_package(${vendor_name}
    TYPE RUN                           # 编译产物形态：RUN/STATIC/SHARED
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

# 添加 Host 与 Kernel 子目录进行编译
add_subdirectory(op_host)
add_subdirectory(op_kernel)
