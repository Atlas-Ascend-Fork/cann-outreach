cmake_minimum_required(VERSION 3.10)
project(add_custom)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_HOME_PATH "/usr/local/Ascend/ascend-toolkit/latest")
else()
    set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}")
endif()
message(STATUS "ASCEND_HOME_PATH: ${ASCEND_HOME_PATH}")

set(SOC_VERSION "ascend910b" CACHE STRING "Ascend SoC version, e.g. ascend910b/ascend310b")

file(GLOB HOST_SRC_FILES ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)
file(GLOB KERNEL_SRC_FILES ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)

add_library(add_custom SHARED ${HOST_SRC_FILES})
target_include_directories(add_custom PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ASCEND_HOME_PATH}/include
    ${ASCEND_HOME_PATH}/include/exe_graph
    ${ASCEND_HOME_PATH}/include/register
    ${ASCEND_HOME_PATH}/include/graph
    ${ASCEND_HOME_PATH}/include/ge
    ${ASCEND_HOME_PATH}/include/tiling
    ${ASCEND_HOME_PATH}/include/runtime
)
target_link_libraries(add_custom PRIVATE
    -L${ASCEND_HOME_PATH}/lib64
    -Wl,--no-as-needed
    -lregister
    -lexe_graph
    -lge_runner
    -lgraph
    -lplatform
    -Wl,--as-needed
)

set(KERNEL_OUTPUT_DIR ${CMAKE_BINARY_DIR}/kernels)
file(MAKE_DIRECTORY ${KERNEL_OUTPUT_DIR})

find_program(CCEC_EXECUTABLE ccec
    HINTS
    ${ASCEND_HOME_PATH}/compiler/ccec_linux_aarch64/bin
    ${ASCEND_HOME_PATH}/compiler/ccec_linux_x86_64/bin
    ${ASCEND_HOME_PATH}/bin
)

if(CCEC_EXECUTABLE)
    message(STATUS "ccec: ${CCEC_EXECUTABLE}")
    foreach(KERNEL_SRC ${KERNEL_SRC_FILES})
        get_filename_component(KERNEL_NAME ${KERNEL_SRC} NAME_WE)
        set(KERNEL_OBJ ${KERNEL_OUTPUT_DIR}/${KERNEL_NAME}.o)
        add_custom_command(OUTPUT ${KERNEL_OBJ}
            COMMAND ${CCEC_EXECUTABLE} --target=${SOC_VERSION}
                -I${CMAKE_CURRENT_SOURCE_DIR}/op_host
                -I${ASCEND_HOME_PATH}/include
                -I${ASCEND_HOME_PATH}/include/ascendc/kernel/standard
                -I${ASCEND_HOME_PATH}/ascendc/include/basic
                -I${ASCEND_HOME_PATH}/ascendc/include/kernels
                -I${ASCEND_HOME_PATH}/ascendc/include/base
                -O2
                -c ${KERNEL_SRC}
                -o ${KERNEL_OBJ}
            DEPENDS ${KERNEL_SRC}
            COMMENT "ccec compiling ${KERNEL_NAME} for ${SOC_VERSION}")
        list(APPEND KERNEL_OBJS ${KERNEL_OBJ})
    endforeach()
    add_custom_target(add_custom_kernel ALL DEPENDS ${KERNEL_OBJS})
else()
    message(WARNING "ccec not found under ${ASCEND_HOME_PATH}, kernel sources will not be compiled")
endif()
