cmake_minimum_required(VERSION 3.10)
project(add_custom_kernel CXX)

# ------------------------------------------------------------------
# CANN (ascend-toolkit) install path (exported by set_env.sh).
# ------------------------------------------------------------------
if(DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
endif()
if(NOT DEFINED ASCEND_HOME_PATH OR ASCEND_HOME_PATH STREQUAL "")
    message(FATAL_ERROR "ASCEND_HOME_PATH is not set. Please source set_env.sh first, e.g.:\n"
                        "  source /usr/local/Ascend/ascend-toolkit/set_env.sh")
endif()

# ------------------------------------------------------------------
# Ascend C device compiler. The Ascend C kernel is cross-compiled for
# the NPU (AI Core) by the CANN device compiler, NOT by the host g++.
# The path below follows the standard toolkit layout; override it with
# -DASCENDC_COMPILER=... if your CANN version places it elsewhere.
# ------------------------------------------------------------------
if(NOT DEFINED ASCENDC_COMPILER)
    set(ASCENDC_COMPILER ${ASCEND_HOME_PATH}/tools/ccec_compiler/bin/ccec_compiler)
endif()

set(KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/add_custom.cc)
set(KERNEL_OUT ${CMAKE_BINARY_DIR}/op_kernel/add_custom.so)
file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/op_kernel)

add_custom_command(
    OUTPUT ${KERNEL_OUT}
    COMMAND ${ASCENDC_COMPILER}
        -I${ASCEND_HOME_PATH}/include
        -I${ASCEND_HOME_PATH}/ascendc/include
        -I${CMAKE_CURRENT_SOURCE_DIR}/../op_host
        -o ${KERNEL_OUT}
        ${KERNEL_SRC}
    DEPENDS ${KERNEL_SRC}
    COMMENT "Compiling Ascend C kernel add_custom -> ${KERNEL_OUT}"
    VERBATIM
)

add_custom_target(add_custom_kernel ALL DEPENDS ${KERNEL_OUT})
