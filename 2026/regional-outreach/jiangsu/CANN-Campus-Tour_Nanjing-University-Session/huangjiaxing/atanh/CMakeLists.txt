cmake_minimum_required(VERSION 3.10)
project(atanh CXX)

# ---------------------------------------------------------------------------
# CANN (Ascend) toolkit location.
# ---------------------------------------------------------------------------
set(ASCEND_HOME "" CACHE PATH
    "Path to the CANN toolkit (e.g. /usr/local/Ascend/ascend-toolkit/latest)")
if(NOT ASCEND_HOME)
    if(DEFINED ENV{ASCEND_HOME})
        set(ASCEND_HOME $ENV{ASCEND_HOME})
    else()
        set(ASCEND_HOME "/usr/local/Ascend/ascend-toolkit/latest")
    endif()
endif()
message(STATUS "atanh: ASCEND_HOME = ${ASCEND_HOME}")

# ---------------------------------------------------------------------------
# Global build settings.
# ---------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# ---------------------------------------------------------------------------
# Sub-builds.
# ---------------------------------------------------------------------------
add_subdirectory(op_host)
add_subdirectory(op_kernel)

message(STATUS "atanh: build configuration complete.")
