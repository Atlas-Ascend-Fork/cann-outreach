# ---------------------------------------------------------------------------
# op_host/CMakeLists.txt
#
# Host-side build for the AddCustom custom operator. Produces:
#   1. add_custom_def.cpp  - generated from add_custom.proto by the CANN `def`
#                            tool (operator registration).
#   2. libadd_custom_host.so - shared library with the tiling, shape inference
#                            and registration code.
# ---------------------------------------------------------------------------

set(OP_NAME add_custom)

# Locate the CANN toolkit.
if (DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_PATH $ENV{ASCEND_HOME_PATH})
else()
    set(ASCEND_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()

# The OpDef registration source is generated from the .proto at build time.
set(OP_DEF_SRC ${CMAKE_CURRENT_BINARY_DIR}/${OP_NAME}_def.cpp)

add_custom_command(
    OUTPUT ${OP_DEF_SRC}
    COMMAND ${ASCEND_PATH}/tools/npu_installdir/bin/def
            --proto=${CMAKE_CURRENT_SOURCE_DIR}/${OP_NAME}.proto
            --def=${OP_DEF_SRC}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${OP_NAME}.proto
    COMMENT "Generating ${OP_NAME}_def.cpp from ${OP_NAME}.proto"
    VERBATIM
)

# Host shared library.
add_library(${OP_NAME}_host SHARED
    ${OP_DEF_SRC}
    ${CMAKE_CURRENT_SOURCE_DIR}/${OP_NAME}.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/${OP_NAME}_tiling.cpp
)

target_include_directories(${OP_NAME}_host PRIVATE
    "${ASCEND_PATH}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_directories(${OP_NAME}_host PRIVATE
    "${ASCEND_PATH}/lib64"
)

target_link_libraries(${OP_NAME}_host PRIVATE
    ascendcl
    gert
    ge_common
    tiling_base
)

# Place the library where the graph engine looks for custom operator libs.
set_target_properties(${OP_NAME}_host PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/op_host
)
