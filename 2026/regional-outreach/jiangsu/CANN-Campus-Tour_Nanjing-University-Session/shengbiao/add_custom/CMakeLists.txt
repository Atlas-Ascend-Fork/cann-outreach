cmake_minimum_required(VERSION 3.16.0)

project(add_custom_prj)

find_package(ASC REQUIRED)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 计算单元（芯片型号），默认 ascend910b，可通过 -DASCEND_COMPUTE_UNIT=xxx 覆盖
if(NOT DEFINED ASCEND_COMPUTE_UNIT OR ASCEND_COMPUTE_UNIT STREQUAL "")
    set(ASCEND_COMPUTE_UNIT ascend910b)
endif()

# 算子包名：.run 安装包安装后的路径为 $ASCEND_HOME_PATH/opp/vendors/add_custom
set(package_name add_custom)

npu_op_package(${package_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}
)

add_subdirectory(op_host)
add_subdirectory(op_kernel)
