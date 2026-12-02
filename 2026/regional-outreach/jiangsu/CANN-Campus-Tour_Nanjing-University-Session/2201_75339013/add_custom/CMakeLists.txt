cmake_minimum_required(VERSION 3.19)
project(AddCustom LANGUAGES C CXX)

set(ASCEND_COMPUTE_UNIT "ascend910b" CACHE STRING "Ascend C build target")
set(vendor_name "training_add_custom" CACHE STRING "Custom operator package vendor")

find_package(ASC REQUIRED)
npu_op_package(${vendor_name}
    TYPE RUN
    CONFIG INSTALL_PATH ${CMAKE_BINARY_DIR}
)

add_subdirectory(op_host)
add_subdirectory(op_kernel)
