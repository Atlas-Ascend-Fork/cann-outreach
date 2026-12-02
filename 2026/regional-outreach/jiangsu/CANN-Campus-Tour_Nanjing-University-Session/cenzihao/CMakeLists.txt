cmake_minimum_required(VERSION 3.19.0)
project(AtanhCustom LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_SKIP_RPATH TRUE)

# Override with -DASCEND_SOC_SERIES=ascend910b, ascend910, etc. to match the
# installed CANN toolkit and target device.
if(NOT DEFINED ASCEND_COMPUTE_UNIT)
    set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING "Ascend AI processor series")
endif()
set(vendor_name "customize" CACHE STRING "Custom operator package vendor")

find_package(ASC REQUIRED)

npu_op_package(${vendor_name}
    TYPE RUN
    CONFIG INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

add_subdirectory(op_host)
add_subdirectory(op_kernel)
