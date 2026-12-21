# =============================================================================
# add_custom 算子工程 CMake 构建配置
#
# 说明:
#   标准自定义算子工程的 CMake 脚手架(含 cmake/ / framework/ / CMakePresets.json
#   等)由 `msopgen gen` 按 CANN 版本自动生成, 不同版本差异较大, 不建议手写。
#   本文件为简化示意, 展示核心构建逻辑; 实际编译请使用 msopgen 生成的工程。
#
# 用法:
#   cmake -S . -B build -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/latest
#   cmake --build build
# =============================================================================
cmake_minimum_required(VERSION 3.16.0)
project(add_custom)

# ---------------------------------------------------------------------------
# 1) 查找 CANN 编译库
#    ASCEND_CANN_PACKAGE_PATH 为 CANN 软件包路径, 可通过 -D 或环境变量传入
# ---------------------------------------------------------------------------
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    message(FATAL_ERROR "ASCEND_CANN_PACKAGE_PATH not set. Use -DASCEND_CANN_PACKAGE_PATH=/path/to/cann")
endif()

find_package(ASC REQUIRED HINTS ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake)

# ---------------------------------------------------------------------------
# 2) 设置算子包信息
# ---------------------------------------------------------------------------
set(package_name customize)  # 自定义算子厂商标识, 避免与其他厂商冲突
set(vendor_name customize)

# 设置算子包形态(RUN 对应 .run 安装包)
npu_op_package(${package_name}
    TYPE RUN
    CONFIG
        ENABLE_SOURCE_PACKAGE True
        ENABLE_BINARY_PACKAGE True
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

# ---------------------------------------------------------------------------
# 3) 添加 Host 侧与 Kernel 侧子目录
#    注意: 标准工程中 op_host/ 与 op_kernel/ 下各有 CMakeLists.txt, 由 msopgen
#    生成。本简化示意假设子目录 CMakeLists.txt 已存在(实际使用时请替换为
#    msopgen 生成的完整版本)。
# ---------------------------------------------------------------------------
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/op_host)
    add_subdirectory(op_host)
endif()

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel)
    add_subdirectory(op_kernel)
endif()

# ---------------------------------------------------------------------------
# 4) 编译选项说明
#    - ASCEND_COMPUTE_UNIT: AI 处理器型号, 如 ascend910b / ascend910 / ascend310p3
#    - CMAKE_BUILD_TYPE: Release / Debug(默认 Release)
#    详细编译选项请参考 CANN 文档「算子工程编译拓展」章节。
# ---------------------------------------------------------------------------