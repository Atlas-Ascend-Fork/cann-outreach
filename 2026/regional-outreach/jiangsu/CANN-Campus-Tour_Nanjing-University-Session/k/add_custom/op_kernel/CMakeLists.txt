# =============================================================================
# add_custom operator CMakeLists.txt
# =============================================================================

set(INC_DIR     ${CMAKE_CURRENT_SOURCE_DIR}/inc)
set(SRC_DIR     ${CMAKE_CURRENT_SOURCE_DIR}/src)
set(EXAMPLE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/example)

# ---------------------------------------------------------------------------
# Include paths
# ---------------------------------------------------------------------------
include_directories(
    ${INC_DIR}
    ${ASCENDC_SDK_PATH}/include
    ${ASCENDC_SDK_PATH}/include/kernel
)

# ---------------------------------------------------------------------------
# Kernel + tiling shared library (the AOT operator artifact)
# ---------------------------------------------------------------------------
add_library(add_custom_kernel SHARED
    ${SRC_DIR}/add_custom_kernel.cpp
    ${SRC_DIR}/add_custom_tiling.cpp
)

# Link the Ascend C kernel runtime
target_link_libraries(add_custom_kernel
    ${ASCENDC_SDK_PATH}/lib64/libascendc_kernel.a
)

# ---------------------------------------------------------------------------
# Example / test
# ---------------------------------------------------------------------------
add_subdirectory(${EXAMPLE_DIR})
