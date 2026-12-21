cmake_minimum_required(VERSION 3.16)
project(AddCustomWrapper NONE)
if(NOT EXISTS "${OP_PROJECT}/build.sh")
    message(FATAL_ERROR "Run bash build.sh to generate the CANN project first")
endif()
add_subdirectory(op_host)
add_subdirectory(op_kernel)
add_custom_target(build_operator
    COMMAND bash ./build.sh
    WORKING_DIRECTORY "${OP_PROJECT}"
    USES_TERMINAL VERBATIM)
