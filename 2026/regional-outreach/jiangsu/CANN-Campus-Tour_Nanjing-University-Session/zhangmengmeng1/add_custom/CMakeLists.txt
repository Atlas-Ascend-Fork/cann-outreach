# =============================================================
# add_custom 算子工程 - 顶层构建配置
# 构建命令:
#   cmake -S . -B build
#   cmake --build build --target binary package --parallel 8
# 或直接执行 ./build.sh
# =============================================================
cmake_minimum_required(VERSION 3.19.0)
project(AddCustom)

# 在加载ASC前配置构建目标。CACHE默认值允许用cmake -D或preset覆盖。
# 默认构建目标为 ascend910b3（Atlas A2系列）；其他芯片型号请同步修改此处
# 以及 op_host/add_custom.cpp 中的 AddConfig(...)，两处需保持一致。
if(NOT DEFINED ASCEND_COMPUTE_UNIT)
    set(ASCEND_SOC_SERIES "ascend910b3" CACHE STRING "AI processor series")
endif()
set(vendor_name "customize" CACHE STRING "Operator package vendor")

# 查找CANN软件包提供的ASC CMake modules（需先加载 set_env.sh）
find_package(ASC REQUIRED)

# 声明算子包
npu_op_package(${vendor_name}
    TYPE RUN                           # 编译产物形态：RUN/STATIC/SHARED
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

add_subdirectory(op_host)
add_subdirectory(op_kernel)
