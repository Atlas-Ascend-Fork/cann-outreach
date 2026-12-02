# op_host: build the host-side operator shared library for atanh.
#
# The host library implements the operator definition (signature, shape
# inference, tiling) and is loaded by the CANN runtime at graph build time.

add_library(atanh_host SHARED
    atanh.cpp
    atanh_tiling.cpp
)

target_include_directories(atanh_host PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${ASCEND_HOME}/include
    ${ASCEND_HOME}/include/operator
)

# Link the CANN operator framework libraries. The exact library names/paths
# depend on the CANN version; adjust the find_library NAMES/PATHS if needed.
find_library(CANN_OP_API_LIB
    NAMES opapi_opdef opapi
    PATHS ${ASCEND_HOME}/lib64
    NO_DEFAULT_PATH
)
find_library(CANN_TILING_LIB
    NAMES tiling_base
    PATHS ${ASCEND_HOME}/lib64
    NO_DEFAULT_PATH
)

target_link_libraries(atanh_host PRIVATE
    ${CANN_OP_API_LIB}
    ${CANN_TILING_LIB}
)

set_target_properties(atanh_host PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
)
