cmake_minimum_required(VERSION 3.19.0)
project(add_custom)

# 1. 在加载ASC前配置构建目标。CACHE默认值允许用cmake -D或preset覆盖。
#    构建目标需与op_host/add_custom.cpp中AICore().AddConfig(...)保持一致。
if(NOT DEFINED ASCEND_COMPUTE_UNIT)
    set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING "AI processor series")
endif()
set(vendor_name "customize" CACHE STRING "Operator package vendor")

# 查找CANN软件包提供的ASC CMake modules
find_package(ASC REQUIRED)

# 2. 设置算子工程的编译产物形态（RUN：生成算子安装包*.run）
npu_op_package(${vendor_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

# 3. 添加Host和核函数（Kernel）子目录进行编译
add_subdirectory(op_host)
add_subdirectory(op_kernel)
