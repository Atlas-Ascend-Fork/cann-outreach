# ============================================================
# add_custom 算子工程顶层 CMakeLists
#
# 聚合 op_host / op_kernel / test 三个子目录：
#   - op_kernel  -> 静态库 libadd_custom_kernel（Kernel 侧）
#   - op_host    -> 静态库 libadd_custom_host（Host 侧 OpDef + Tiling）
#   - test       -> 可执行文件 add_custom_test（CPU 域调试）
#
# 构建与运行（无需 NPU 硬件）：
#   mkdir -p build && cd build
#   cmake -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest ..
#   make
#   ./test/add_custom_test
#
# 各子目录也可独立构建，详见各目录下 CMakeLists.txt 注释。
# NPU 实机部署请使用 msopgen/算子包方式，详见 README.md。
# ============================================================
cmake_minimum_required(VERSION 3.16)
project(add_custom)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 请按本机 CANN 安装路径修改，或通过 -DASCEND_CANN_PACKAGE_PATH=xxx 指定
if(NOT ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()

add_subdirectory(op_kernel)
add_subdirectory(op_host)
add_subdirectory(test)
