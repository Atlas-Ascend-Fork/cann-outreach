cmake_minimum_required(VERSION 3.16)
project(sinh_direct LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}")
set(SOC_VERSION Ascend910B3 CACHE STRING "Target SoC")
set(RUN_MODE npu)
find_file(ASCENDC_MODULE ascendc.cmake PATHS
    "${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/tikcpp/ascendc_kernel_cmake"
    "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake"
    "${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake"
    "${ASCEND_CANN_PACKAGE_PATH}/ascendc_devkit/tikcpp/ascendc_kernel_cmake"
    NO_DEFAULT_PATH)
if(NOT ASCENDC_MODULE)
    message(FATAL_ERROR "ascendc.cmake missing. Set ASCEND_HOME_PATH or ASCENDC_MODULE.")
endif()
include("${ASCENDC_MODULE}")
ascendc_library(kernels STATIC sinh_direct.cpp)
add_executable(run_lab main.cpp)
target_include_directories(run_lab PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/include)
target_link_directories(run_lab PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/lib64)
target_link_libraries(run_lab PRIVATE kernels ascendcl)
