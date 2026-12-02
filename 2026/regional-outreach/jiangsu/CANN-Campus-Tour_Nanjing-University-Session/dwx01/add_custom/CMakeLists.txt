# =============================================================================
# add_custom 算子工程 CMakeLists.txt（构建配置）
#
# 本文件声明自定义算子包，加载 CANN 软件包提供的 ASC CMake 模块，
# 并分别编译 Host 侧（op_host）与 Kernel 侧（op_kernel），
# 最终生成 .run 格式的算子安装包。
#
# 快速构建（详见 build.sh）：
#   cmake -S . -B build
#   cmake --build build --target binary package --parallel 8
# =============================================================================
cmake_minimum_required(VERSION 3.19.0)
project(add_custom)

# -----------------------------------------------------------------------------
# 构建目标（AI 处理器系列）
# - 默认 ascend910b，可通过 -DASCEND_SOC_SERIES=<series> 覆盖（如 ascend310p3）
# - 必须与 op_host/add_custom.cpp 中 AddConfig 的参数保持一致
# -----------------------------------------------------------------------------
if(NOT DEFINED ASCEND_COMPUTE_UNIT)
    set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING "AI processor series")
endif()

# 算子包 vendor 名（决定部署目录 opp/vendors/<vendor>/）
set(vendor_name "customize" CACHE STRING "Operator package vendor")

# 查找 CANN 软件包提供的 ASC CMake 模块
# （find_package(ASC) 依赖 set_env.sh 配置好的 CANN 环境变量）
find_package(ASC REQUIRED)

# 声明算子包：编译产物为 .run 安装包，输出到 build 目录
npu_op_package(${vendor_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

# 分别编译 Host 侧与 Kernel 侧
add_subdirectory(op_host)
add_subdirectory(op_kernel)
