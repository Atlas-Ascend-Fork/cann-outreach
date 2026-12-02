cmake_minimum_required(VERSION 3.16)

project(add_custom)

if("${CMAKE_SOURCE_DIR}" STREQUAL "${CMAKE_BINARY_DIR}")
    message(FATAL_ERROR "In-source builds are not supported. Run ./build.sh instead.")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/out")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/out")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/out")

# ---------------------------------------------------------------------------
# Locate the CANN toolkit.
# ---------------------------------------------------------------------------
if(NOT DEFINED ASCEND_HOME_PATH OR "${ASCEND_HOME_PATH}" STREQUAL "")
    if(DEFINED ENV{ASCEND_HOME_PATH} AND NOT "$ENV{ASCEND_HOME_PATH}" STREQUAL "")
        set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}")
    elseif(EXISTS "/usr/local/Ascend/ascend-toolkit/latest")
        set(ASCEND_HOME_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    elseif(EXISTS "$ENV{HOME}/Ascend/ascend-toolkit/latest")
        set(ASCEND_HOME_PATH "$ENV{HOME}/Ascend/ascend-toolkit/latest")
    else()
        message(FATAL_ERROR
            "CANN toolkit was not found. Set ASCEND_HOME_PATH or pass "
            "-DASCEND_HOME_PATH=/path/to/ascend-toolkit/latest.")
    endif()
endif()

get_filename_component(ASCEND_HOME_PATH "${ASCEND_HOME_PATH}" ABSOLUTE)
if(NOT EXISTS "${ASCEND_HOME_PATH}/include")
    message(FATAL_ERROR
        "Invalid ASCEND_HOME_PATH='${ASCEND_HOME_PATH}': include directory is missing.")
endif()
set(ASCEND_HOME_PATH "${ASCEND_HOME_PATH}" CACHE PATH "CANN toolkit root" FORCE)
set(ASCEND_CANN_PACKAGE_PATH "${ASCEND_HOME_PATH}" CACHE PATH "CANN package root" FORCE)

set(SOC_VERSION "Ascend910B1" CACHE STRING "Ascend AI processor model")
if("${SOC_VERSION}" STREQUAL "")
    message(FATAL_ERROR "SOC_VERSION must not be empty.")
endif()

# ---------------------------------------------------------------------------
# Load the Ascend C kernel build helpers.
# ---------------------------------------------------------------------------
set(ASCENDC_CMAKE_DIR "")
set(_cann_cmake_candidates
    "${ASCEND_HOME_PATH}/compiler/tikcpp/ascendc_kernel_cmake"
    "${ASCEND_HOME_PATH}/tools/tikcpp/ascendc_kernel_cmake"
    "${ASCEND_HOME_PATH}/ascendc_devkit/tikcpp/samples/cmake")

foreach(_candidate IN LISTS _cann_cmake_candidates)
    if(EXISTS "${_candidate}/ascendc.cmake")
        set(ASCENDC_CMAKE_DIR "${_candidate}")
        break()
    endif()
endforeach()

if("${ASCENDC_CMAKE_DIR}" STREQUAL "")
    message(FATAL_ERROR
        "ascendc.cmake was not found under ${ASCEND_HOME_PATH}. "
        "Check that the Ascend C toolkit is installed correctly.")
endif()

message(STATUS "CANN toolkit      : ${ASCEND_HOME_PATH}")
message(STATUS "Ascend C CMake dir: ${ASCENDC_CMAKE_DIR}")
message(STATUS "SOC_VERSION       : ${SOC_VERSION}")

include("${ASCENDC_CMAKE_DIR}/ascendc.cmake")

# ---------------------------------------------------------------------------
# Host side: operator prototype, shape/type inference and tiling.
# ---------------------------------------------------------------------------
add_library(add_custom_host SHARED
    "${CMAKE_CURRENT_SOURCE_DIR}/op_host/add_custom.cpp"
)

target_include_directories(add_custom_host PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/op_host"
    "${ASCEND_HOME_PATH}/include"
    "${ASCEND_HOME_PATH}/include/external"
)

# CANN host-side libraries use the pre-C++11 std::string ABI by default.
target_compile_definitions(add_custom_host PRIVATE _GLIBCXX_USE_CXX11_ABI=0)

set(_cann_lib_dir "${ASCEND_HOME_PATH}/lib64")
if(NOT EXISTS "${_cann_lib_dir}" AND EXISTS "${ASCEND_HOME_PATH}/lib")
    set(_cann_lib_dir "${ASCEND_HOME_PATH}/lib")
endif()

set(ADD_CUSTOM_HOST_LIBS "")
foreach(_lib_name IN ITEMS register tiling_api platform ascendalog graph ge_common)
    find_library(ADD_CUSTOM_${_lib_name}_LIBRARY
        NAMES "${_lib_name}"
        PATHS "${_cann_lib_dir}"
        NO_DEFAULT_PATH)
    if(ADD_CUSTOM_${_lib_name}_LIBRARY)
        list(APPEND ADD_CUSTOM_HOST_LIBS "${ADD_CUSTOM_${_lib_name}_LIBRARY}")
    else()
        message(STATUS "CANN library '${_lib_name}' not found; relying on runtime linkage")
    endif()
endforeach()

target_link_libraries(add_custom_host PRIVATE
    ${ADD_CUSTOM_HOST_LIBS}
    ${CMAKE_DL_LIBS}
)

# ---------------------------------------------------------------------------
# Kernel side. The canonical tiling header lives in op_host/ and is shared.
# ---------------------------------------------------------------------------
ascendc_library(add_custom_kernel STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/add_custom.cpp"
)

ascendc_include_directories(add_custom_kernel PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/op_host"
)

message(STATUS "add_custom_host  -> ${CMAKE_BINARY_DIR}/out/libadd_custom_host.so")
message(STATUS "add_custom_kernel-> ${CMAKE_BINARY_DIR}/out/libadd_custom_kernel.a")
