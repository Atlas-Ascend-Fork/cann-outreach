cmake_minimum_required(VERSION 3.19.0)
project(add_custom LANGUAGES CXX)

# 默认目标 AI 处理器系列，可通过 -DASCEND_SOC_SERIES=xxx 覆盖
if(NOT DEFINED ASCEND_SOC_SERIES)
    set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING "Target Ascend AI processor series")
endif()

if(NOT DEFINED vendor_name)
    set(vendor_name "customize" CACHE STRING "Custom operator package vendor name")
endif()

# 查找 CANN 提供的 ASC CMake 模块
if(DEFINED ASCEND_CANN_PACKAGE_PATH)
    find_package(ASC REQUIRED HINTS "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake")
else()
    find_package(ASC REQUIRED)
endif()

# 声明自定义算子安装包（RUN 安装形态）
npu_op_package(${vendor_name}
    TYPE RUN
    CONFIG
        ENABLE_SOURCE_PACKAGE True
        ENABLE_BINARY_PACKAGE True
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

add_subdirectory(op_host)
add_subdirectory(op_kernel)
