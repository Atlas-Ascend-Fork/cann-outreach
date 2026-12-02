# =============================================================================
# CMakeLists.txt — build the add_custom Ascend C operator
#
# Requires the Ascend CANN toolkit. Set ASCEND_HOME / ASCEND_HOME_PATH to the
# toolkit root, e.g. /usr/local/Ascend/ascend-toolkit/latest
#
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
#   cmake --build build
# =============================================================================
cmake_minimum_required(VERSION 3.10)
project(add_custom)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# -----------------------------------------------------------------------------
# 1. Locate the CANN toolkit
# -----------------------------------------------------------------------------
if(DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_HOME "$ENV{ASCEND_HOME_PATH}")
elseif(DEFINED ENV{ASCEND_HOME})
    set(ASCEND_HOME "$ENV{ASCEND_HOME}")
else()
    set(ASCEND_HOME "/usr/local/Ascend/ascend-toolkit/latest")
endif()
message(STATUS "ASCEND_HOME = ${ASCEND_HOME}")

# -----------------------------------------------------------------------------
# 2. AI-core cross-compiler (aarch64). The CANN environment (setenv.sh) usually
#    puts it on PATH; otherwise look in the known toolkit location.
# -----------------------------------------------------------------------------
if(NOT CMAKE_CXX_COMPILER)
    find_program(ASCEND_CXX
        NAMES aarch64-linux-ohos-g++ aarch64-linux-gnu-g++ g++
        PATHS
            "${ASCEND_HOME}/tools/ccec_compiler/aarch64-linux-ohos/bin"
            "${ASCEND_HOME}/tools/ccec_compiler/bin"
            NO_DEFAULT_PATH)
    if(ASCEND_CXX)
        set(CMAKE_CXX_COMPILER "${ASCEND_CXX}" CACHE FILEPATH "AI-core C++ compiler")
    endif()
endif()
message(STATUS "CXX compiler = ${CMAKE_CXX_COMPILER}")

# -----------------------------------------------------------------------------
# 3. Include paths
#    - kernel_operator.h and tiling/* live under ${ASCEND_HOME}/include
#    - the tiling header lives next to the sources
# -----------------------------------------------------------------------------
include_directories(
    "${ASCEND_HOME}/include"
    "${CMAKE_SOURCE_DIR}/Kernels/add_custom"
)

# -----------------------------------------------------------------------------
# 4. Targets: device kernel + host tiling (both compiled into the operator)
# -----------------------------------------------------------------------------
set(ASCENDC_FLAGS -O2 -fPIC)

add_library(add_custom_kernel OBJECT
    Kernels/add_custom/add_custom.cpp)
target_compile_options(add_custom_kernel PRIVATE ${ASCENDC_FLAGS})

add_library(add_custom_tiling OBJECT
    Kernels/add_custom/add_custom_tiling.cpp)
target_compile_options(add_custom_tiling PRIVATE ${ASCENDC_FLAGS})

set_target_properties(add_custom_kernel add_custom_tiling PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    OUTPUT_NAME add_custom
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)
