# op_kernel: build the AscendC kernel for the atanh operator.
#
# The AscendC kernel is compiled with the CANN AscendC toolchain (not g++).
# The exact compiler path depends on the CANN version and is configurable via
# the ASCENDC_COMPILER variable.

set(KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/atanh_kernel.cpp)
set(KERNEL_OBJ ${CMAKE_BINARY_DIR}/kernel/atanh_kernel.o)

if(NOT DEFINED ASCENDC_COMPILER)
    # Default to the CANN AscendC compiler location; override as needed.
    set(ASCENDC_COMPILER ${ASCEND_HOME}/tools/ascendc/ascendc-compiler)
endif()

file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/kernel)

add_custom_command(
    OUTPUT ${KERNEL_OBJ}
    COMMAND ${CMAKE_COMMAND} -E echo "Building AscendC kernel atanh with ${ASCENDC_COMPILER}"
    COMMAND ${ASCENDC_COMPILER}
            --input ${KERNEL_SRC}
            --output ${KERNEL_OBJ}
            --include ${ASCEND_HOME}/include
            --include ${CMAKE_SOURCE_DIR}/op_host
            --dtype float16
    DEPENDS ${KERNEL_SRC} ${CMAKE_SOURCE_DIR}/op_host/atanh_tiling.h
    COMMENT "Compiling atanh AscendC kernel"
    VERBATIM
)

add_custom_target(atanh_kernel DEPENDS ${KERNEL_OBJ})
