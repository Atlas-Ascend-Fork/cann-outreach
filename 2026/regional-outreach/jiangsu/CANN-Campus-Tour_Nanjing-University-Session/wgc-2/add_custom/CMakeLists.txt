cmake_minimum_required(VERSION 3.16.0)
project(add_custom)

# ASCEND_CANN_PACKAGE_PATH 为 CANN 软件包路径, 由 build.sh 通过环境变量传入
find_package(ASC REQUIRED HINTS ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake)

# 算子包名称: RUN 模式下同时作为部署后的目录名
set(package_name add_custom)

# 构建产物形态: .run 自定义算子安装包
npu_op_package(${package_name}
    TYPE RUN
    CONFIG
        ENABLE_SOURCE_PACKAGE True
        ENABLE_BINARY_PACKAGE True
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

add_subdirectory(op_host)
add_subdirectory(op_kernel)
