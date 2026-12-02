# =============================================================================
# Relu 算子 CMake 构建入口
#
# 构建产物（默认安装到 build_out/out）：
#   packages/vendors/<vendor_name>/
#     ├── op_proto/lib/linux/<arch>/libcust_opsproto_rt2.0.so          算子原型库
#     ├── op_impl/ai_core/tbe/op_tiling/lib/linux/<arch>/libcust_opmaster_rt2.0.so
#     │                                                                Tiling 库
#     ├── op_impl/ai_core/tbe/kernel/<soc>/relu/relu.o                 Kernel 二进制
#     └── version.info                                                 版本信息
#
# 公共函数与变量位于 scripts/cmake/：
#   config.cmake  —— CANN 路径、vendor 名、目标 SoC、编译选项
#   intf.cmake    —— CANN 头文件与库搜索路径
#   func.cmake    —— kernel 编译、系统架构、AI Core 架构映射
#   package.cmake —— 安装包目录约定
# =============================================================================
cmake_minimum_required(VERSION 3.16.0)
project(relu_custom VERSION 1.0.0 LANGUAGES CXX)

include(${CMAKE_CURRENT_SOURCE_DIR}/scripts/cmake/config.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/scripts/cmake/intf.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/scripts/cmake/func.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/scripts/cmake/package.cmake)

add_subdirectory(op_host)
add_subdirectory(op_kernel)

# -----------------------------------------------------------------------------
# 版本信息
# -----------------------------------------------------------------------------
string(TIMESTAMP RELU_COMPILE_TIME "%Y-%m-%d %H:%M:%S" UTC)
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/version.info
     "version=${PROJECT_VERSION}\n"
     "project=${PROJECT_NAME}\n"
     "compute_unit=${ASCEND_COMPUTE_UNIT}\n"
     "compile_time=${RELU_COMPILE_TIME}\n")
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/version.info
        DESTINATION packages/vendors/${vendor_name})
