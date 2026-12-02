# =============================================================================
# op_host/CMakeLists.txt
# Builds the host-side tiling code for add_custom into a library that the CANN
# build system links and registers (see op_def/add_custom.tikg -> tiling.library).
# =============================================================================

set(TILING_NAME add_custom_tiling)

file(GLOB TILING_SRC ${CMAKE_CURRENT_SOURCE_DIR}/src/op_tiling/*.cpp)

if(NOT TILING_SRC)
    message(FATAL_ERROR "[add_custom] no tiling sources found under op_host/src/op_tiling")
endif()

add_library(${TILING_NAME} STATIC ${TILING_SRC})

target_include_directories(${TILING_NAME} PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${ASCEND_INCLUDE_DIR}
)

# CANN host tiling + op-def libraries.
target_link_libraries(${TILING_NAME} PUBLIC
    ${ASCEND_LIB_DIR}/libtiling_base.a
    ${ASCEND_LIB_DIR}/libopdef.a
)

# Install the tiling library into the operator package directory (opp/).
install(TARGETS ${TILING_NAME}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_PREFIX}/opp
    LIBRARY DESTINATION ${CMAKE_INSTALL_PREFIX}/opp
)
