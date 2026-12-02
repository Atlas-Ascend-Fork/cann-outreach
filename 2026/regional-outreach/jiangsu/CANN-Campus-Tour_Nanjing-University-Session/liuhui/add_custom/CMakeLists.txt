cmake_minimum_required(VERSION 3.13)
project(add_custom CXX)

# ===================== CANN 路径配置 =====================
# 方式 1：通过 -DCANN_PACKAGE_PATH 传入
# 方式 2：默认使用 /usr/local/Ascend/ascend-toolkit/latest
if(NOT DEFINED CANN_PACKAGE_PATH)
    if(DEFINED ENV{CANN_PACKAGE_PATH})
        set(CANN_PACKAGE_PATH $ENV{CANN_PACKAGE_PATH})
    else()
        set(CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    endif()
endif()

# ===================== 编译选项 =====================
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 昇腾芯片 SOC 版本（Ascend 310 = 310, Ascend 910 = 910）
set(SOC_VERSION "Ascend310" CACHE STRING "Target SoC version")
set_property(CACHE SOC_VERSION PROPERTY STRINGS "Ascend310" "Ascend910")

# Ascend C 头文件 & 库路径
set(ASCENDC_INCLUDE_DIR "${CANN_PACKAGE_PATH}/include/bisheng")
set(ASCENDC_LIB_DIR     "${CANN_PACKAGE_PATH}/lib64")

# ===================== 编译算子 .so =====================
add_library(add_custom_op MODULE op_kernel/add_custom.cpp)

target_include_directories(add_custom_op PRIVATE
    ${ASCENDC_INCLUDE_DIR}
)

target_link_directories(add_custom_op PRIVATE
    ${ASCENDC_LIB_DIR}
)

# 链接 Ascend C 运行时库
target_link_libraries(add_custom_op PRIVATE
    ascendcl
)

# 编译参数
target_compile_options(add_custom_op PRIVATE
    -D${SOC_VERSION}
    -g
    -O2
    -fPIC
)

# 输出目录
set_target_properties(add_custom_op PROPERTIES
    PREFIX ""
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/output"
)

message(STATUS "CANN_PACKAGE_PATH = ${CANN_PACKAGE_PATH}")
message(STATUS "SOC_VERSION       = ${SOC_VERSION}")
message(STATUS "Output .so ->     ${CMAKE_BINARY_DIR}/output/add_custom_op.so")
