# ============================================================================
# add_custom 算子工程 —— 顶层 CMakeLists.txt
#
# 作用：
#  1. 配置构建目标（昇腾设备系列 ASCEND_SOC_SERIES）与算子包厂商标识；
#  2. find_package 找到 CANN 软件包提供的 ASC CMake modules；
#  3. npu_op_package 声明算子包形态（RUN = 可部署的 run 包）；
#  4. add_subdirectory 编译 op_host（Host 侧）与 op_kernel（Kernel 侧）。
# ============================================================================
cmake_minimum_required(VERSION 3.19.0)
project(AddCustom)

# 在加载 ASC 之前配置构建目标。CACHE 默认值允许用 cmake -D 覆盖，
# build.sh 默认会传入 -DASCEND_SOC_SERIES。
# 注意：该值必须与 op_host/add_custom.cpp 中 AddConfig() 的取值保持一致。
# TODO: 请将 "ascend910b" 修改为你的昇腾设备系列（如 ascend310p）。
if(NOT DEFINED ASCEND_COMPUTE_UNIT)
    set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING "AI processor series (e.g. ascend910b / ascend310p)")
endif()
# 算子包厂商标识，用于区分不同厂商的算子包。
set(vendor_name "customize" CACHE STRING "Operator package vendor")

# 查找 CANN 软件包提供的 ASC CMake modules。
# 若 CANN 不在默认位置，请先设置 ASCEND_HOME_PATH（build.sh 会处理）
# 或将 CANN 包的 cmake 路径加入 CMAKE_PREFIX_PATH。
find_package(ASC REQUIRED)

# 声明算子包：RUN 模式生成可部署的 .run 算子安装包。
npu_op_package(${vendor_name}
    TYPE RUN
    CONFIG
        ENABLE_SOURCE_PACKAGE True     # 将源码打包到 run 包中
        ENABLE_BINARY_PACKAGE True     # 编译 Kernel 二进制
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

# 编译 Host 侧与 Kernel 侧子目录。
add_subdirectory(op_host)
add_subdirectory(op_kernel)
