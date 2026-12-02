cmake_minimum_required(VERSION 3.19.0)
project(gcd123_ops)

# 1. 在加载 ASC 前设置配置默认值，也可由命令行或 preset 传入
#    示例：cmake -DASCEND_SOC_SERIES=ascend910b3 ..
set(ASCEND_SOC_SERIES "ascend910b3" CACHE STRING "AI processor series")
set(vendor_name "customize" CACHE STRING "Operator package vendor")
find_package(ASC REQUIRED)

# 2. 设置算子工程的编译产物形态（RUN：生成算子部署包 *.run）
set(package_name ${vendor_name})
npu_op_package(${package_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

# 3. 添加 Host 和核函数（Kernel）子目录进行编译
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/op_host)
    add_subdirectory(op_host)
endif()
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel)
    add_subdirectory(op_kernel)
endif()
