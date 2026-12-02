# add_custom 算子工程顶层 CMakeLists.txt
# 声明算子包并添加 op_host、op_kernel 子目录
cmake_minimum_required(VERSION 3.19.0)
project(AddCustom)

# 在加载 ASC 前配置构建目标。CACHE 默认值允许用 cmake -D 或 preset 覆盖。
# ascendxxx 请替换为实际构建目标（如 ascend910b / ascend310p 等），
# 需与 op_host/add_custom.cpp 中 AddConfig("ascendxxx") 保持一致。
if(NOT DEFINED ASCEND_COMPUTE_UNIT)
    set(ASCEND_SOC_SERIES "ascendxxx" CACHE STRING "AI processor series")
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
