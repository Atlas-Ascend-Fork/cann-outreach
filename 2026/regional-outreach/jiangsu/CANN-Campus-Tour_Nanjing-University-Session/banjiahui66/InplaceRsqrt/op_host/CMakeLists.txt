# ===========================================================================
# InplaceRsqrt - host (tiling) side build.
#
# Produces a shared library containing the tiling function that the CANN
# tiling framework calls when the operator is compiled into a graph/stream.
# ===========================================================================

set(OP_HOST_LIB inplace_rsqrt_host)

add_library(${OP_HOST_LIB} SHARED
    op_host.cpp
)

# The tiling header lives next to the source; the CANN tiling framework
# headers come from the toolkit.
target_include_directories(${OP_HOST_LIB} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${ASCEND_HOME_PATH}/include
)

# Toolkit library search path (tiling framework, etc.).
target_link_directories(${OP_HOST_LIB} PRIVATE
    ${ASCEND_HOME_PATH}/lib64
)

# The tiling framework symbols are resolved by the host at load time; keep the
# link lightweight. Adjust the library list to match your CANN release if the
# framework exposes a dedicated tiling library.
set_target_properties(${OP_HOST_LIB} PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
)
