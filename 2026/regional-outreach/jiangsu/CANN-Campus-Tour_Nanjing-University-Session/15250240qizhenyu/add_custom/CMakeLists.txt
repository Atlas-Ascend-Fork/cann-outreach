# ---------------------------------------------------------------------------
# CMakeLists.txt (top level)
#
# Build configuration for the AddCustom Ascend C custom operator.
# Orchestrates the kernel (Ascend C) and host (tiling / registration) builds.
# ---------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.10.2)
project(add_custom C CXX)

# ---------------------------------------------------------------------------
# CANN / Ascend environment
# ---------------------------------------------------------------------------
if (DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_PATH $ENV{ASCEND_HOME_PATH})
else()
    set(ASCEND_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()

# Make the CANN path visible to the sub-projects.
set(ASCEND_PATH "${ASCEND_PATH}" CACHE PATH "Path to the CANN toolkit" FORCE)

# Common include directories.
include_directories(
    "${ASCEND_PATH}/include"
    "${CMAKE_SOURCE_DIR}/op_host"
    "${CMAKE_SOURCE_DIR}/op_kernel"
)

# ---------------------------------------------------------------------------
# Sub-projects
# ---------------------------------------------------------------------------
add_subdirectory(op_kernel)
add_subdirectory(op_host)

message(STATUS "AddCustom custom operator configured.")
message(STATUS "  CANN path : ${ASCEND_PATH}")
message(STATUS "  kernel    : ${CMAKE_BINARY_DIR}/op_kernel/add_custom.o")
message(STATUS "  host lib  : ${CMAKE_BINARY_DIR}/op_host/libadd_custom_host.so")
