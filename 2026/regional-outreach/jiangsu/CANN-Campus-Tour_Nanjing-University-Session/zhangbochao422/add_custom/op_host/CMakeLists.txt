# ---------------------------------------------------------------------------
# op_host: host-side operator definition + tiling.
# Builds the host plugin shared library that the CANN framework loads to
# obtain the operator definition and to run the tiling.
# ---------------------------------------------------------------------------

set(OP_NAME add_custom)

add_library(${OP_NAME}_host SHARED
    ${OP_NAME}.cpp
    ${OP_NAME}_tiling.cpp
)

# Headers: the operator sources + the shared tiling header live here.
target_include_directories(${OP_NAME}_host PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)

# CANN host headers / libraries (paths provided by the top-level CMakeLists).
if(DEFINED CANN_INCLUDE_ROOT)
    target_include_directories(${OP_NAME}_host PUBLIC ${CANN_INCLUDE_ROOT})
endif()
if(DEFINED CANN_LIB_ROOT)
    target_link_directories(${OP_NAME}_host PUBLIC ${CANN_LIB_ROOT})
endif()

# Core CANN host libraries. Exact names may vary slightly across CANN
# releases; adjust if a library is not found on your installation.
target_link_libraries(${OP_NAME}_host PUBLIC
    opapi
    register
    tiling_base
    ge_common
    graph
)

set_target_properties(${OP_NAME}_host PROPERTIES
    OUTPUT_NAME ${OP_NAME}
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/op_host
)
