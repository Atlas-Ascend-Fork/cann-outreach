# atanh 算子工程根构建配置
# 通过 build.sh 或以下方式指定 CANN 包路径：
#   cmake -B build_out -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest
cmake_minimum_required(VERSION 3.16.0)

project(atanh)

set(CMAKE_BUILD_TYPE "Release")
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()
message(STATUS "ASCEND_CANN_PACKAGE_PATH: ${ASCEND_CANN_PACKAGE_PATH}")

# CANN 随包提供的算子构建模块（npu_op_code_gen / npu_op_library / npu_op_package_add）
list(APPEND CMAKE_MODULE_PATH "${ASCEND_CANN_PACKAGE_PATH}/tools/cmake")

# 自定义算子包名与自动生成代码输出目录
set(package_name ${PROJECT_NAME})
set(ASCEND_AUTOGEN_PATH ${CMAKE_BINARY_DIR}/autogen)
file(MAKE_DIRECTORY ${ASCEND_AUTOGEN_PATH})

add_subdirectory(op_host)
add_subdirectory(op_kernel)
