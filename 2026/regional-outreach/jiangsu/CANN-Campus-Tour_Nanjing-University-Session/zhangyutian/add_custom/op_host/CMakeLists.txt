cmake_minimum_required(VERSION 3.13)
project(add_custom_host CXX)

# ------------------------------------------------------------
# Host 侧 Tiling 库（在 x86 主机上以普通 C++ 编译）
# ------------------------------------------------------------
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${ASCEND_INSTALL_PATH}/include
    ${ASCEND_INSTALL_PATH}/include/public
)

add_library(add_custom_tiling SHARED add_custom.cpp)

target_link_libraries(add_custom_tiling PRIVATE
    ${ASCEND_INSTALL_PATH}/lib64/libtiling_base.so
    ${ASCEND_INSTALL_PATH}/lib64/libregister.so
    ${ASCEND_INSTALL_PATH}/lib64/libopdef_util.so
)

set_target_properties(add_custom_tiling PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/host_lib"
    BUILD_RPATH "${ASCEND_INSTALL_PATH}/lib64"
    INSTALL_RPATH "${ASCEND_INSTALL_PATH}/lib64"
)
