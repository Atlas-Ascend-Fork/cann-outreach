cmake_minimum_required(VERSION 3.16)
project(add_custom LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED ENV{ASCEND_TOOLKIT_HOME})
    set(ASCEND_TOOLKIT_HOME "/usr/local/Ascend/ascend-toolkit/latest")
else()
    set(ASCEND_TOOLKIT_HOME "$ENV{ASCEND_TOOLKIT_HOME}")
endif()

if(NOT DEFINED ENV{ASCEND_TOOLKIT_PATH})
    set(ASCEND_TOOLKIT_PATH "${ASCEND_TOOLKIT_HOME}")
else()
    set(ASCEND_TOOLKIT_PATH "$ENV{ASCEND_TOOLKIT_PATH}")
endif()

if(NOT DEFINED SOC_VERSION)
    set(SOC_VERSION "$ENV{SOC_VERSION}")
endif()

if(SOC_VERSION STREQUAL "")
    message(FATAL_ERROR "SOC_VERSION is required, for example: SOC_VERSION=Ascend310B")
endif()

set(ASCEND_CANN_PATH "${ASCEND_TOOLKIT_PATH}/${SOC_VERSION}")
set(OP_NAME "add_custom")
set(OP_TYPE "dynamic")

set(OPS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel")
set(HOST_DIR "${CMAKE_CURRENT_SOURCE_DIR}/op_host")
set(OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/output")

file(MAKE_DIRECTORY "${OUTPUT_DIR}")

add_library(${OP_NAME}_kernel OBJECT
    "${OPS_DIR}/${OP_NAME}.cpp"
)

target_include_directories(${OP_NAME}_kernel PRIVATE
    "${ASCEND_CANN_PATH}/include"
    "${ASCEND_CANN_PATH}/include/ascendc"
)

target_compile_options(${OP_NAME}_kernel PRIVATE
    -O2
    -std=c++17
    -mascii
)

add_custom_command(TARGET ${OP_NAME}_kernel POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "${OUTPUT_DIR}"
    COMMAND echo "Kernel object built for ${SOC_VERSION}"
)

add_custom_target(copy_host_sources ALL
    COMMAND ${CMAKE_COMMAND} -E copy_directory "${HOST_DIR}" "${OUTPUT_DIR}/host"
    COMMENT "Copying host sources"
)

add_custom_target(package_op ALL
    DEPENDS ${OP_NAME}_kernel copy_host_sources
    COMMAND echo "Package placeholder created under ${OUTPUT_DIR}"
    COMMENT "Please use the CANN custom operator packaging flow to generate .om from ${OUTPUT_DIR}"
)