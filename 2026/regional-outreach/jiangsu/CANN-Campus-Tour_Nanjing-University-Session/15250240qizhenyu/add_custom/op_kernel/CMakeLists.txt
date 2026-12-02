# ---------------------------------------------------------------------------
# op_kernel/CMakeLists.txt
#
# Kernel-side build for the AddCustom custom operator (Ascend C).
# Compiles add_custom.cpp with the Ascend C compiler into add_custom.o.
# ---------------------------------------------------------------------------

set(OP_NAME add_custom)

# Locate the CANN toolkit.
if (DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_PATH $ENV{ASCEND_HOME_PATH})
else()
    set(ASCEND_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()

# Ascend C (kernel) compiler.
set(ASCENDC_COMPILER ${ASCEND_PATH}/bin/ascendc)
set(KERNEL_OBJ ${CMAKE_CURRENT_BINARY_DIR}/${OP_NAME}.o)

add_custom_command(
    OUTPUT ${KERNEL_OBJ}
    COMMAND ${ASCENDC_COMPILER}
        --cpath=${ASCEND_PATH}/include
        --incpath=${CMAKE_SOURCE_DIR}/op_host
        -o ${KERNEL_OBJ}
        ${CMAKE_CURRENT_SOURCE_DIR}/${OP_NAME}.cpp
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${OP_NAME}.cpp
    COMMENT "Compiling ${OP_NAME} kernel (Ascend C) -> ${KERNEL_OBJ}"
    VERBATIM
)

add_custom_target(${OP_NAME}_kernel ALL DEPENDS ${KERNEL_OBJ})
