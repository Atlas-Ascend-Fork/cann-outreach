cmake_minimum_required(VERSION 3.10)
project(add_custom_host CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ------------------------------------------------------------------
# CANN (ascend-toolkit) install path. Expected to be exported after
# sourcing set_env.sh (ASCEND_HOME_PATH).
# ------------------------------------------------------------------
if(DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
endif()
if(NOT DEFINED ASCEND_HOME_PATH OR ASCEND_HOME_PATH STREQUAL "")
    message(FATAL_ERROR "ASCEND_HOME_PATH is not set. Please source set_env.sh first, e.g.:\n"
                        "  source /usr/local/Ascend/ascend-toolkit/set_env.sh")
endif()

# ------------------------------------------------------------------
# Tiling plugin (host side): implements AddCustomTilingFunc() and is
# registered via REGISTER_TILING_DATA_PLUGINS_V2. Produced as
# libtiling_add_custom.so, which must match "tiling_library_path" in
# op_def/add_custom.json.
# ------------------------------------------------------------------
add_library(tiling_add_custom SHARED add_custom_tiling.cc)
set_target_properties(tiling_add_custom PROPERTIES
    OUTPUT_NAME "tiling_add_custom"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/op_host"
)
target_include_directories(tiling_add_custom PRIVATE
    ${ASCEND_HOME_PATH}/include
    ${CMAKE_CURRENT_SOURCE_DIR}
)
# Link against the CANN host-side tiling / registration / opdef libraries.
# Note: exact library names may vary slightly between CANN minor versions;
# adjust if your toolkit ships them under a different name.
target_link_libraries(tiling_add_custom PRIVATE
    ${ASCEND_HOME_PATH}/lib64/libregister.so
    ${ASCEND_HOME_PATH}/lib64/libopdef.so
    ${ASCEND_HOME_PATH}/lib64/libge_tiling_base.so
    ${ASCEND_HOME_PATH}/lib64/libge_common_utils.so
)
