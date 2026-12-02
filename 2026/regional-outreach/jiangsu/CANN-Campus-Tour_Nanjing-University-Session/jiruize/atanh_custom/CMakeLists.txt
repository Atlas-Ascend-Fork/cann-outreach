# atanh 自定义算子顶层构建配置
cmake_minimum_required(VERSION 3.16.3)
project(atanh_custom LANGUAGES CXX)

# ---------------- CANN 工具链路径 ----------------
if(NOT DEFINED ASCEND_HOME_PATH)
    if(DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
    else()
        set(ASCEND_HOME_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    endif()
endif()
message(STATUS "ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}")

# ---------------- 目标芯片 ----------------
if(NOT DEFINED SOC)
    set(SOC "ascend910b")
endif()
message(STATUS "SOC = ${SOC}")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# CANN 头文件 / 库目录
set(CANN_INCLUDE "${ASCEND_HOME_PATH}/include")
set(CANN_LIB "${ASCEND_HOME_PATH}/lib64")

add_subdirectory(op_host)
add_subdirectory(op_kernel)
