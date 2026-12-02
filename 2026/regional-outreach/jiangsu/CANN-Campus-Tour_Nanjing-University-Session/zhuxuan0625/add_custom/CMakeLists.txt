cmake_minimum_required(VERSION 3.16.0)
project(add_custom_opp)

find_package(ASC REQUIRED)

if(NOT DEFINED vendor_name)
    set(vendor_name add_custom)
endif()

set(package_name ${vendor_name})

npu_op_package(${package_name}
    TYPE RUN
    CONFIG
    INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

add_subdirectory(op_host)
add_subdirectory(op_kernel)
