# add_custom 算子工程顶层 CMakeLists
cmake_minimum_required(VERSION 3.19.0)
project(opp)

# AI 处理器系列（按实际环境修改，如 ascend910b / ascend910_93 / ascend310p3）
set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING "AI processor series")
# 算子包厂商标识（用于区分不同厂商的算子包）
set(vendor_name "customize" CACHE STRING "Operator package vendor")

# 查找 CANN 提供的 ASC 工具链与 CMake modules
find_package(ASC REQUIRED)

# 使 Kernel 侧可引用 Host 侧共用的 Tiling 头文件（op_host/add_custom_tiling.h）
include_directories(${CMAKE_SOURCE_DIR}/op_host)

# 设置算子工程编译产物形态
set(package_name ${vendor_name})
npu_op_package(${package_name}
    TYPE RUN                                       # 编译产物形态：RUN / STATIC / SHARED
    CONFIG
        ENABLE_SOURCE_PACKAGE True                 # 将源码打包进 run 包
        ENABLE_BINARY_PACKAGE True                 # 编译 Kernel 二进制
        INSTALL_PATH ${CMAKE_BINARY_DIR}/          # package 安装位置
)

# 添加 Host 与 Kernel 子目录进行编译
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/op_host)
    add_subdirectory(op_host)
endif()
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel)
    add_subdirectory(op_kernel)
endif()
