cmake_minimum_required(VERSION 3.19.0)
project(relu_custom)

# AI 处理器系列（ascend910b / ascend310p / ascend310b 等），可通过 -D 或 preset 覆盖
set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING "AI processor series")
# 算子包厂商名，部署后位于 $ASCEND_OPP_PATH/vendors/<vendor_name>/
set(vendor_name "customize" CACHE STRING "Operator package vendor")

find_package(ASC REQUIRED)

# 算子包形态：RUN（生成可部署的 .run 安装包）
set(package_name ${vendor_name})
npu_op_package(${package_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/op_host)
    add_subdirectory(op_host)
endif()

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel)
    add_subdirectory(op_kernel)
endif()
