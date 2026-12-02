# =============================================================================
# Top-level CMakeLists.txt for add_custom operator
# =============================================================================
cmake_minimum_required(VERSION 3.13)
project(add_custom CXX)

# ---------------------------------------------------------------------------
# Ascend C SDK path
# Override with:  cmake .. -DASCEND_HOME=/path/to/ascend-toolkit/latest
# ---------------------------------------------------------------------------
if(NOT DEFINED ASCEND_HOME)
    # Common default install locations (Linux)
    if(EXISTS "/usr/local/Ascend/ascend-toolkit/latest")
        set(ASCEND_HOME "/usr/local/Ascend/ascend-toolkit/latest")
    elseif(EXISTS "/usr/local/Ascend/ascend-toolkit")
        set(ASCEND_HOME "/usr/local/Ascend/ascend-toolkit")
    else()
        message(WARNING
            "ASCEND_HOME not set and no default found. "
            "Please pass -DASCEND_HOME=<path> to cmake.")
        set(ASCEND_HOME "/usr/local/Ascend/ascend-toolkit/latest")
    endif()
endif()

set(ASCENDC_SDK_PATH "${ASCEND_HOME}/ascendc")
message(STATUS "ASCEND_HOME      = ${ASCEND_HOME}")
message(STATUS "ASCENDC_SDK_PATH = ${ASCENDC_SDK_PATH}")

add_subdirectory(add_custom)
