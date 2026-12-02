# ===========================================================================
# AddCustom 算子工程 —— 顶层 CMake 构建配置
#
# 构建流程：
#   1. find_package(ASC) : 加载 CANN 软件包提供的 npu_op_* 系列 CMake 接口
#      （位于 <CANN路径>/compiler/tikcpp/ascendc_kernel_cmake）；
#   2. npu_op_package    : 声明算子包形态（RUN 安装包）与 vendor 信息；
#   3. add_subdirectory  : 依次编译 op_host（Tiling / 原型 / aclnn 库）与
#      op_kernel（核函数二进制）。
#
# 配置命令（由 build.sh 自动执行）：
#   cmake -S . -B build_out \
#       -DASCEND_CANN_PACKAGE_PATH=<CANN软件包安装路径> \
#       -DASCEND_SOC_SERIES=<昇腾AI处理器系列>
# ===========================================================================

cmake_minimum_required(VERSION 3.16.0)
project(add_custom)

# ---------------------------------------------------------------------------
# 1. 查找 CANN 编译库（npu_op_* 接口由 CANN 软件包提供）
#    ${ASCEND_CANN_PACKAGE_PATH} 为 CANN 软件包安装路径，由 build.sh 传入
# ---------------------------------------------------------------------------
find_package(ASC REQUIRED
    HINTS ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake)

# ---------------------------------------------------------------------------
# 2. 目标昇腾 AI 处理器系列
#    需与 op_host/add_custom.cpp 中 AICore().AddConfig(...) 的型号保持一致，
#    请通过 npu-smi info 查询实际型号后替换
# ---------------------------------------------------------------------------
set(ASCEND_SOC_SERIES "Ascend910B" CACHE STRING "Ascend AI processor series")
message(STATUS "ASCEND_SOC_SERIES = ${ASCEND_SOC_SERIES}")

# ---------------------------------------------------------------------------
# 3. 设置算子工程编译产物形态
#    vendor_name : 厂商名，部署后算子存放于 opp/vendors/<vendor_name> 下
#    TYPE RUN    : 生成可部署的 custom_opp_*.run 安装包
# ---------------------------------------------------------------------------
set(vendor_name "customize")
set(package_name ${vendor_name})
npu_op_package(${package_name}
    TYPE RUN
    CONFIG
        ENABLE_SOURCE_PACKAGE True
        ENABLE_BINARY_PACKAGE True
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

# ---------------------------------------------------------------------------
# 4. 添加 Host 侧与 Kernel 侧子目录进行编译
# ---------------------------------------------------------------------------
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/op_host)
    add_subdirectory(op_host)
endif()
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel)
    add_subdirectory(op_kernel)
endif()
