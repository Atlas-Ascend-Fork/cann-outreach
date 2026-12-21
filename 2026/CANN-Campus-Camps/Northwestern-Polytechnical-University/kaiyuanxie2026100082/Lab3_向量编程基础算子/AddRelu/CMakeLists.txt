cmake_minimum_required(VERSION 3.16)
project(Lab3_AddRelu LANGUAGES C CXX)

set(SOC_VERSION "Ascend910B3" CACHE STRING "Target SoC")
set(RUN_MODE "npu" CACHE STRING "Execution mode")
set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}" CACHE PATH "CANN root")
set(CMAKE_BUILD_TYPE "Debug" CACHE STRING "Build type" FORCE)

# 与本机已验证的 HelloWorld 工程使用相同的 CANN 搜索路径。
find_path(ASCENDC_CMAKE_DIR NAMES ascendc.cmake
    PATHS "${ASCEND_CANN_PACKAGE_PATH}"
    PATH_SUFFIXES tools/tikcpp/ascendc_kernel_cmake
                  compiler/tikcpp/ascendc_kernel_cmake
                  ascendc_devkit/tikcpp/samples/cmake
    NO_DEFAULT_PATH)
if(NOT ASCENDC_CMAKE_DIR)
    message(FATAL_ERROR "Cannot find ascendc.cmake under ${ASCEND_CANN_PACKAGE_PATH}")
endif()
message(STATUS "Target: ${SOC_VERSION}, CANN: ${ASCEND_CANN_PACKAGE_PATH}")
include("${ASCENDC_CMAKE_DIR}/ascendc.cmake")
ascendc_library(kernels STATIC addrelu_custom.cpp)

add_executable(main main.cpp)
target_compile_features(main PRIVATE cxx_std_17)
target_include_directories(main PRIVATE "${ASCEND_CANN_PACKAGE_PATH}/include")
target_link_directories(main PRIVATE "${ASCEND_CANN_PACKAGE_PATH}/lib64")
target_link_libraries(main PRIVATE kernels ascendcl runtime)
