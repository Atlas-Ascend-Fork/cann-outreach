cmake_minimum_required(VERSION 3.16.0)
project(add_custom)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if (NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    message(WARNING "ASCEND_CANN_PACKAGE_PATH not set, using default: ${ASCEND_CANN_PACKAGE_PATH}")
endif()

# 生成自定义算子包(custom_opp_*.run)
add_custom_operator(add_custom
    SOURCES
        op_host/add_custom.cpp
        op_kernel/add_custom.cpp
    FRAMEWORK_TYPE
        AICORE
    OPP_PACKAGE_DIR
        ${CMAKE_CURRENT_BINARY_DIR}
)
