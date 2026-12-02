# ---------------------------------------------------------------------------
# op_kernel: Ascend C kernel implementation.
# Builds the kernel shared library that runs on the NPU.
#
# NOTE: The Ascend C kernel is normally compiled with the Ascend C / bisheng
# toolchain provided by the CANN SDK. The CMake target below sets the include
# paths so the shared tiling header and the Ascend C headers resolve; the
# actual device compile is performed by the CANN build tool (see build.sh /
# scripts/op_build.py). Adjust the include path to your CANN installation.
# ---------------------------------------------------------------------------

set(OP_NAME add_custom)

add_library(${OP_NAME}_kernel SHARED
    ${OP_NAME}.cpp
)

# The kernel includes the shared tiling header from op_host, plus the
# Ascend C SDK headers.
target_include_directories(${OP_NAME}_kernel PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/op_host
)

# Ascend C (device) SDK include root (path provided by the top-level CMakeLists).
if(DEFINED ASCEND_C_INCLUDE)
    target_include_directories(${OP_NAME}_kernel PUBLIC ${ASCEND_C_INCLUDE})
endif()

set_target_properties(${OP_NAME}_kernel PROPERTIES
    OUTPUT_NAME ${OP_NAME}
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/op_kernel
)
