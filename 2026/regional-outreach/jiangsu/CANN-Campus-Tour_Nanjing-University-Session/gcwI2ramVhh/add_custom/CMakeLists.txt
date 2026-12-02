cmake_minimum_required(VERSION 3.16)

find_package(ASC REQUIRED)
project(cann_add_custom LANGUAGES ASC CXX)

add_executable(add_custom_demo op_host/main.asc)
target_compile_options(add_custom_demo PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-2201>
)
set_target_properties(add_custom_demo PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
