cmake_minimum_required(VERSION 3.16)
project(add_custom LANGUAGES NONE)
find_program(MSOPGEN msopgen)
if(NOT MSOPGEN)
    message(FATAL_ERROR "Activate the CANN environment and add msopgen to PATH")
endif()
set(SOC "ascend910B1" CACHE STRING "msOpGen target chip in the 910B family")
set(src "${CMAKE_CURRENT_SOURCE_DIR}")
set(stage "${CMAKE_CURRENT_BINARY_DIR}/AddCustom")
add_custom_command(OUTPUT "${stage}/.generated"
    COMMAND "${MSOPGEN}" gen -i "${src}/op_host/add_custom.json"
            -c "ai_core-${SOC}" -lan cpp -out "${stage}"
    COMMAND "${CMAKE_COMMAND}" -E touch "${stage}/.generated"
    DEPENDS "${src}/op_host/add_custom.json"
    VERBATIM)
add_custom_target(package_op ALL
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "${src}/op_host/add_custom.cpp" "${src}/op_host/add_custom_tiling.h" "${stage}/op_host/"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "${src}/op_kernel/add_custom.cpp" "${stage}/op_kernel/add_custom.cpp"
    COMMAND "${CMAKE_COMMAND}" -E chdir "${stage}" bash build.sh
    DEPENDS "${stage}/.generated"
    VERBATIM)
