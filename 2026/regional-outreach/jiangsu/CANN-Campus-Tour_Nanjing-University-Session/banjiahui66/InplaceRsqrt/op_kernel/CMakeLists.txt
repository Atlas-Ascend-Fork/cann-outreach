# ===========================================================================
# InplaceRsqrt - kernel (device) side build.
#
# Compiles the AscendC kernel into a relocatable object (InplaceRsqrt.o) using
# the AscendC compiler that ships with the CANN toolkit.
# ===========================================================================

set(KERNEL_NAME InplaceRsqrt)
set(KERNEL_SRC  ${CMAKE_CURRENT_SOURCE_DIR}/inplace_rsqrt.cpp)
set(KERNEL_OUT  ${CMAKE_CURRENT_BINARY_DIR}/${KERNEL_NAME}.o)

# Locate the AscendC compiler under the toolkit.
find_program(ASCENDC_COMPILER
    NAMES ascendc
    HINTS ${ASCEND_HOME_PATH}/bin
    NO_DEFAULT_PATH
)

if(NOT ASCENDC_COMPILER)
    message(WARNING
        "AscendC compiler not found at ${ASCEND_HOME_PATH}/bin/ascendc.\n"
        "Kernel target will build nothing. Set ASCEND_HOME / ASCEND_HOME_PATH\n"
        "or pass -DASCENDC_COMPILER=<path> to point at the toolkit.")
    # Provide a no-op target so the overall build still configures.
    add_custom_target(${KERNEL_NAME}_kernel
        COMMAND ${CMAKE_COMMAND} -E echo "Skipping kernel compile (no AscendC compiler)."
    )
    return()
endif()

message(STATUS "Using AscendC compiler: ${ASCENDC_COMPILER}")

# The kernel includes the shared tiling header from op_host/.
add_custom_command(
    OUTPUT ${KERNEL_OUT}
    COMMAND ${ASCENDC_COMPILER}
            -c ${KERNEL_SRC}
            -o ${KERNEL_OUT}
            -I ${CMAKE_CURRENT_SOURCE_DIR}
            -I ${CMAKE_SOURCE_DIR}/op_host
            --soc_version=${SOC_VERSION}
            -D__DAVinci__
    DEPENDS ${KERNEL_SRC}
            ${CMAKE_SOURCE_DIR}/op_host/tiling.h
    COMMENT "Compiling AscendC kernel -> ${KERNEL_NAME}.o"
    VERBATIM
)

add_custom_target(${KERNEL_NAME}_kernel ALL DEPENDS ${KERNEL_OUT})
