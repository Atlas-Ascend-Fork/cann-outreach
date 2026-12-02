# =============================================================================
# add_custom 自定义算子工程 - 顶层 CMake 构建配置
#
# 依赖 CANN 软件包提供的 CMake modules（ASC 包），
# 通过 find_package(ASC REQUIRED) 查找。
# =============================================================================
cmake_minimum_required(VERSION 3.16.0)
project(add_custom C CXX)

# CANN 软件包路径（可通过 -DASCEND_CANN_PACKAGE_PATH=<path> 传入）
if (NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    if (DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_HOME_PATH})
    elseif (DEFINED ENV{ASCEND_HOME})
        set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_HOME})
    endif()
endif()

# 查找 CANN 软件包提供的 CMake modules
find_package(ASC REQUIRED HINTS ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 算子支持的 AI 处理器型号（请按实际硬件调整，如 ascend910b / ascend310b）
if (NOT DEFINED ASCEND_COMPUTE_UNIT OR ASCEND_COMPUTE_UNIT STREQUAL "")
    set(ASCEND_COMPUTE_UNIT ascend910b)
endif()
message(STATUS "ASCEND_COMPUTE_UNIT: ${ASCEND_COMPUTE_UNIT}")

# 算子包名（决定部署产物目录名）
set(package_name add_custom)

# 设置算子工程的编译产物形态：生成算子 run 安装包
npu_op_package(${package_name}
    TYPE RUN
    CONFIG
        ENABLE_SOURCE_PACKAGE False
        ENABLE_BINARY_PACKAGE True
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

# 添加 op_host / op_kernel 子目录进行编译
if (EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/op_host)
    add_subdirectory(op_host)
endif()
if (EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel)
    add_subdirectory(op_kernel)
endif()
