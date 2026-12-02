# add_custom Host 侧 CMake 配置
cmake_minimum_required(VERSION 3.13)

set(CMAKE_CXX_STANDARD 17)

# 头文件包含目录（含 Host/Kernel 共用的 tiling 头）
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# CANN 相关包含与库路径（依赖实际 CANN 安装位置）
if (DEFINED ASCEND_HOME AND NOT "${ASCEND_HOME}" STREQUAL "")
    include_directories(${ASCEND_HOME}/include)
    link_directories(${ASCEND_HOME}/lib64)
endif ()

# tiling 源文件
file(GLOB TILING_SRC ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp)

# Host 侧 tiling 动态库
add_library(add_custom_tiling SHARED ${TILING_SRC})
set_target_properties(add_custom_tiling PROPERTIES
    PREFIX "lib"
    SUFFIX ".so"
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/op_host
)

# 安装规则
install(TARGETS add_custom_tiling LIBRARY DESTINATION lib64)
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/add_custom.def DESTINATION op/pkg)
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/include/add_custom_tiling.h DESTINATION include)
