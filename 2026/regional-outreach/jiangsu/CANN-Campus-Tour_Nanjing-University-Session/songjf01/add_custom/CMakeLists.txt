# =============================================================================
# add_custom 算子工程顶层构建配置
#
# 编译形态: RUN (custom_opp_*.run 算子安装包)，支持 aclnn 单算子 API 调用。
# 依赖: CANN 软件包以 CMake modules 形式提供 ASC 接口 (npu_op_* 系列)。
#
# 常用变量 (可通过 cmake -D 覆盖):
#   ASCEND_CANN_PACKAGE_PATH  CANN 软件包安装路径，默认 /usr/local/Ascend/cann
#   ASCEND_SOC_SERIES         构建目标(计算单元)，默认 ascend910b，
#                             须与 op_host/add_custom.cpp 中 AddConfig 取值一致
#   vendor_name               算子包厂商名称，默认 customize
# =============================================================================
cmake_minimum_required(VERSION 3.19.0)
project(add_custom)

# CANN 软件包安装路径
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/cann" CACHE PATH "CANN软件包安装路径")
endif()

# 构建目标(计算单元)。使用 CACHE 默认值，允许用 cmake -D 或 preset 覆盖。
# 注意: 如需通过 -DASCEND_COMPUTE_UNIT=... 覆盖构建目标，请勿同时设置
# ASCEND_SOC_SERIES，两个变量同时被设置会导致 CMake 配置阶段报错。
if(NOT DEFINED ASCEND_COMPUTE_UNIT)
    set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING "AI处理器计算单元(构建目标)")
endif()
set(vendor_name "customize" CACHE STRING "算子包厂商名称")

# 查找 CANN 软件包提供的 ASC CMake modules
find_package(ASC REQUIRED
    HINTS ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake
)

# 声明算子包: RUN 形态，编译产物 (custom_opp_*.run) 输出到 build 目录
npu_op_package(${vendor_name}
    TYPE RUN
    CONFIG
        ENABLE_SOURCE_PACKAGE True    # 是否将源码打包到 run 包中
        ENABLE_BINARY_PACKAGE True    # 是否编译核函数 (Kernel) 二进制
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

# 编译 Host 侧与核函数 (Kernel) 侧
add_subdirectory(op_host)
add_subdirectory(op_kernel)
