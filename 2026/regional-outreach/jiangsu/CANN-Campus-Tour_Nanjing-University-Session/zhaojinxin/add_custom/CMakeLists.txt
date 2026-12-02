# ============================================================
# add_custom operator - top-level CMake build configuration
#
# Sub-projects:
#   op_host/   -> host-side tiling plugin  (libtiling_add_custom.so)
#   op_kernel/ -> Ascend C device kernel   (add_custom.so)
#
# Build (from the project root, with the CANN env sourced):
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
#   cmake --build build -j
# (or simply run ./build.sh, which also packages the op.)
# ============================================================
cmake_minimum_required(VERSION 3.10)
project(add_custom)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_subdirectory(op_host)
add_subdirectory(op_kernel)
