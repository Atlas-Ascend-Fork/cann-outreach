cmake_minimum_required(VERSION 3.16)
project(add_custom LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(AscendC REQUIRED)

add_subdirectory(op_kernel)
add_subdirectory(op_host)
