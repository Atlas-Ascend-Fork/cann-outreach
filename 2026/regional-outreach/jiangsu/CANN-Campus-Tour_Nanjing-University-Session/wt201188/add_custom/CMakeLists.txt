# AddCustom 算子工程顶层构建配置
#
# 编译流程：
#   1. 根据 op_host 侧算子实现自动生成 aclnn 单算子 API 代码（aclnn_add_custom.h / aclnn_*.cpp）
#   2. 编译 Tiling 实现与算子原型注册，生成 Tiling 动态库（cust_optiling）
#   3. 编译 Ascend C 核函数，生成 Kernel 库（ascendc_kernels）
#   4. 编译 aclnn 实现并链接 Kernel 库，生成单算子 API 动态库（cust_opapi），打包为 .run 安装包
cmake_minimum_required(VERSION 3.19.0)
project(AddCustom)

# 构建目标：AI 处理器系列
# 注意：必须与 op_host/add_custom.cpp 中 AICore().AddConfig(...) 的取值保持一致
if(NOT DEFINED ASCEND_COMPUTE_UNIT)
    set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING "AI processor series")
endif()

# 算子包 vendor 名（部署目录为 ${ASCEND_OPP_PATH}/vendors/<vendor_name>/）
set(vendor_name "customize" CACHE STRING "Operator package vendor")

# 查找 CANN 软件包提供的 ASC CMake modules（npu_op_* 系列接口）
# 依赖已加载 CANN 环境变量：source /usr/local/Ascend/cann/set_env.sh
find_package(ASC REQUIRED)

# 声明算子包
npu_op_package(${vendor_name}
    TYPE RUN                           # 编译产物形态：RUN/STATIC/SHARED
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

add_subdirectory(op_host)
add_subdirectory(op_kernel)
