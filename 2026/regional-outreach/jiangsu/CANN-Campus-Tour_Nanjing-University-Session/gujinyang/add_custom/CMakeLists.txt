cmake_minimum_required(VERSION 3.13)
project(add_custom)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---------------------------------------------------------------------------
# CANN / Ascend toolkit path
# ---------------------------------------------------------------------------
if(DEFINED ENV{ASCEND_HOME})
    set(ASCEND_HOME $ENV{ASCEND_HOME})
elseif(DEFINED ENV{ASCEND_AISTUDIO_HOME})
    set(ASCEND_HOME $ENV{ASCEND_AISTUDIO_HOME})
else()
    # Default for a Linux Ascend toolkit installation.
    set(ASCEND_HOME "/usr/local/Ascend/ascend-toolkit/latest")
endif()

message(STATUS "ASCEND_HOME = ${ASCEND_HOME}")

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/build_out)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/build_out)

# ---------------------------------------------------------------------------
# Include / link directories
# ---------------------------------------------------------------------------
include_directories(
    ${ASCEND_HOME}/include
    ${ASCEND_HOME}/include/aicpu
    ${ASCEND_HOME}/include/acl
    ${ASCEND_HOME}/include/st
    ${PROJECT_SOURCE_DIR}/op_host
)

link_directories(${ASCEND_HOME}/lib64)

# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------
# Operator kernel shared object (compiled with the Ascend C compiler).
add_library(add_custom_op SHARED
    ${PROJECT_SOURCE_DIR}/op_kernel/add_custom.cpp
)
set_target_properties(add_custom_op PROPERTIES
    PREFIX ""
    SUFFIX ".so"
)
target_link_libraries(add_custom_op
    acl_op_compiler
    stdc++
)

# Tiling host library.
add_library(add_custom_tiling_lib SHARED
    ${PROJECT_SOURCE_DIR}/op_host/add_custom_tiling.cpp
)
set_target_properties(add_custom_tiling_lib PROPERTIES
    PREFIX ""
    SUFFIX ".so"
)
target_link_libraries(add_custom_tiling_lib
    acl_tiling
    stdc++
)

install(FILES ${PROJECT_SOURCE_DIR}/scripts/add_custom.json
        DESTINATION ${CMAKE_LIBRARY_OUTPUT_DIRECTORY}
)
