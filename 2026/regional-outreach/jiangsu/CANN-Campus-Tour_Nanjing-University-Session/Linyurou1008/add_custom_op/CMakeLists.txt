cmake_minimum_required(VERSION 3.10)

project(add_custom_op VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Ascend C compiler settings
# Set ASCEND_HOME to your Ascend toolkit installation path
if(NOT DEFINED ENV{ASCEND_HOME})
    message(WARNING "ASCEND_HOME not set. Please set it to your Ascend toolkit path.")
    message(WARNING "Example: export ASCEND_HOME=/usr/local/Ascend/ascend-toolkit/latest")
endif()

# Include directories
include_directories(
    ${CMAKE_SOURCE_DIR}/op_host
    ${CMAKE_SOURCE_DIR}/op_kernel
    ${CMAKE_SOURCE_DIR}/include
)

# Source files
set(HOST_SOURCES
    op_host/add_custom_op.cpp
)

set(KERNEL_SOURCES
    op_kernel/add_custom_kernel.cpp
)

# Build kernel shared library
add_library(add_custom_kernel SHARED ${KERNEL_SOURCES})

# Build host shared library
add_library(add_custom_host SHARED ${HOST_SOURCES})

# Link libraries
target_link_libraries(add_custom_kernel PRIVATE ascendcl)
target_link_libraries(add_custom_host PRIVATE ascendcl)

# Set output directories
set_target_properties(add_custom_kernel PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

set_target_properties(add_custom_host PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

# Install targets
install(TARGETS add_custom_kernel add_custom_host
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
)

install(FILES
    op_host/add_custom_tiling.h
    DESTINATION include
)

# Print build info
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "Install prefix: ${CMAKE_INSTALL_PREFIX}")
message(STATUS "ASCEND_HOME: $ENV{ASCEND_HOME}")