cmake_minimum_required(VERSION 3.19)
project(CannRelu LANGUAGES NONE)
find_program(MSOPGEN msopgen REQUIRED)
set(stage "${CMAKE_CURRENT_BINARY_DIR}/vendor-project")
add_custom_command(
    OUTPUT "${stage}/build.sh"
    COMMAND "${MSOPGEN}" gen -i "${CMAKE_CURRENT_SOURCE_DIR}/scripts/relu.json"
            -c ai_core-Ascend910B -lan cpp -out "${stage}"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/relu.json"
    VERBATIM)
add_custom_target(relu_package
    COMMAND "${CMAKE_COMMAND}" -E copy_directory "${CMAKE_CURRENT_SOURCE_DIR}/op_host" "${stage}/op_host"
    COMMAND "${CMAKE_COMMAND}" -E copy_directory "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel" "${stage}/op_kernel"
    COMMAND "${CMAKE_COMMAND}" -E chdir "${stage}" bash ./build.sh
    DEPENDS "${stage}/build.sh"
    USES_TERMINAL VERBATIM)
