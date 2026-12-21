cmake_minimum_required(VERSION 3.16)
project(add_custom LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(ASCEND_COMPUTE_UNIT "ascend910b")
set(vendor_name campusadd)
set(ASCEND_AUTOGEN_PATH "${CMAKE_BINARY_DIR}/autogen")
find_package(ASC REQUIRED HINTS
    "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake")
npu_op_package(${vendor_name} TYPE RUN CONFIG
    ENABLE_SOURCE_PACKAGE TRUE ENABLE_BINARY_PACKAGE TRUE
    INSTALL_PATH "${CMAKE_BINARY_DIR}/")
add_subdirectory(op_host)
add_subdirectory(op_kernel)