cmake_minimum_required(VERSION 3.16)
project(add_custom LANGUAGES CXX)

set(RUN_MODE "npu" CACHE STRING "Run mode: npu or cpu")
set(SOC_VERSION "Ascend910B1" CACHE STRING "Ascend chip model")
set(cann_default "$ENV{ASCEND_HOME_PATH}")
if(NOT cann_default)
    set(cann_default "/usr/local/Ascend/ascend-toolkit/latest")
endif()
set(ASCEND_CANN_PACKAGE_PATH "${cann_default}" CACHE PATH "CANN toolkit root")
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(kernel_source "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/add_custom.cpp")
set(host_source "${CMAKE_CURRENT_SOURCE_DIR}/op_host/main.cpp")

if(RUN_MODE STREQUAL "cpu")
    find_package(tikicpulib REQUIRED CONFIG HINTS
        "${ASCEND_CANN_PACKAGE_PATH}/tools/tikicpulib/lib/cmake"
        "${ASCEND_CANN_PACKAGE_PATH}/toolkit/tools/tikicpulib/lib/cmake")
    add_executable(add_custom "${host_source}" "${kernel_source}")
    target_compile_definitions(add_custom PRIVATE ASCENDC_CPU_DEBUG)
    target_link_libraries(add_custom PRIVATE "tikicpulib::${SOC_VERSION}")
elseif(RUN_MODE STREQUAL "npu")
    find_file(ASCENDC_CMAKE_FILE NAMES ascendc.cmake PATHS
        "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake"
        "${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake"
        "${ASCEND_CANN_PACKAGE_PATH}/tikcpp/ascendc_kernel_cmake"
        "${ASCEND_CANN_PACKAGE_PATH}/toolkit/tools/tikcpp/ascendc_kernel_cmake"
        NO_DEFAULT_PATH)
    if(NOT ASCENDC_CMAKE_FILE)
        message(FATAL_ERROR "ascendc.cmake not found. Source CANN set_env.sh or set ASCEND_CANN_PACKAGE_PATH.")
    endif()
    include("${ASCENDC_CMAKE_FILE}")
    ascendc_library(add_custom_kernel SHARED "${kernel_source}")

    find_library(ASCEND_RUNTIME NAMES ascendcl acl_rt PATHS
        "${ASCEND_CANN_PACKAGE_PATH}/lib64"
        "${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/lib64"
        "${ASCEND_CANN_PACKAGE_PATH}/runtime/lib64"
        NO_DEFAULT_PATH)
    if(NOT ASCEND_RUNTIME)
        message(FATAL_ERROR "CANN runtime library not found under ASCEND_CANN_PACKAGE_PATH.")
    endif()
    add_executable(add_custom "${host_source}")
    target_include_directories(add_custom PRIVATE "${ASCEND_CANN_PACKAGE_PATH}/include")
    target_link_libraries(add_custom PRIVATE add_custom_kernel "${ASCEND_RUNTIME}")
else()
    message(FATAL_ERROR "Unsupported RUN_MODE: ${RUN_MODE}")
endif()
