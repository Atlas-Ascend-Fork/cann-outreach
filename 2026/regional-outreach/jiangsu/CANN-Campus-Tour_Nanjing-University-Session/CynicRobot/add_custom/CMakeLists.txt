cmake_minimum_required(VERSION 3.19)
project(add_custom LANGUAGES CXX)

set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}" CACHE PATH "CANN Toolkit root")
set(ASCEND_COMPUTE_UNIT ascend910b CACHE STRING "Build target for this operator")
if(NOT ASCEND_COMPUTE_UNIT STREQUAL "ascend910b")
    message(FATAL_ERROR "This project registers AddCustom for ascend910b.")
endif()

find_package(ASC REQUIRED HINTS
    "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake")

set(package_name cann_camp_add_custom)
npu_op_package(${package_name}
    TYPE RUN
    CONFIG
        ENABLE_SOURCE_PACKAGE True
        ENABLE_BINARY_PACKAGE True
        INSTALL_PATH "${CMAKE_BINARY_DIR}/"
)

add_subdirectory(op_host)
add_subdirectory(op_kernel)
