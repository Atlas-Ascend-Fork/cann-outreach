cmake_minimum_required(VERSION 3.16)

project(atanh LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 未显式指定 CANN 路径时，尝试自动探测
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    if(DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_HOME_PATH})
    elseif(EXISTS /usr/local/Ascend/ascend-toolkit/latest)
        set(ASCEND_CANN_PACKAGE_PATH /usr/local/Ascend/ascend-toolkit/latest)
    elseif(EXISTS $ENV{HOME}/Ascend/ascend-toolkit/latest)
        set(ASCEND_CANN_PACKAGE_PATH $ENV{HOME}/Ascend/ascend-toolkit/latest)
    else()
        message(FATAL_ERROR "未找到 CANN 工具链，请通过 -DASCEND_CANN_PACKAGE_PATH 或环境变量 ASCEND_HOME_PATH 指定")
    endif()
endif()

message(STATUS "ASCEND_CANN_PACKAGE_PATH = ${ASCEND_CANN_PACKAGE_PATH}")

# 使用 CANN 提供的 AscendC 构建 helper
list(APPEND CMAKE_MODULE_PATH "${ASCEND_CANN_PACKAGE_PATH}/tools/cmake")
include(cmake/npu.cmake)

# 可选：显式指定目标平台，如 Ascend910B1
if(DEFINED ASCEND_TARGET)
    npu_project(atanh SOC_VERSION ${ASCEND_TARGET})
else()
    npu_project(atanh)
endif()

# Host 侧源文件
file(GLOB HOST_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp")
# Kernel 侧源文件
file(GLOB KERNEL_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp")

# 生成自定义算子库
npu_add_ops(atanh
    SOURCES ${HOST_SOURCES} ${KERNEL_SOURCES}
)
