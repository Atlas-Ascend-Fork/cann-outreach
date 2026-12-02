cmake_minimum_required(VERSION 3.16)

# dav-2201 = Atlas A2/A3 系列；Ascend 950 用 dav-3510
set(CMAKE_ASC_ARCHITECTURES "dav-2201" CACHE STRING "NPU architecture, e.g. dav-2201")

find_package(ASC REQUIRED)

project(add_custom LANGUAGES ASC CXX)

add_executable(add_custom
    add_custom.asc
)

target_compile_options(add_custom PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=${CMAKE_ASC_ARCHITECTURES}>
)

message(STATUS "[add_custom] arch=${CMAKE_ASC_ARCHITECTURES}")
