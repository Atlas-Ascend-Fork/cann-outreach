# add_custom 算子工程构建配置（根 CMakeLists.txt）
# 依赖 CANN 软件包以 CMake modules 形式提供的 npu_op_* 系列接口

cmake_minimum_required(VERSION 3.19.0)
project(AddCustom)

# 在加载 ASC 之前配置构建目标。CACHE 默认值允许用 -D 或 preset 覆盖。
# 请修改为实际 AI 处理器系列（如 ascend910b / ascend310b 等），
# 并保证与 op_host/add_custom.cpp 中 AddConfig 的取值一致。
if(NOT DEFINED ASCEND_COMPUTE_UNIT)
    set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING "AI processor series")
endif()
# 算子包 vendor 名称
set(vendor_name "customize" CACHE STRING "Operator package vendor")

# 查找 CANN 软件包提供的 ASC CMake modules
find_package(ASC REQUIRED)

# 声明算子包
npu_op_package(${vendor_name}
    TYPE RUN                              # 编译产物形态：RUN/STATIC/SHARED
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

add_subdirectory(op_host)
add_subdirectory(op_kernel)
