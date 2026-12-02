cmake_minimum_required(VERSION 3.12)
project(atanh LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Release)

# CANN 包路径，可用 -DASCEND_CANN_PACKAGE_PATH=xxx 覆盖
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH /usr/local/Ascend/ascend-toolkit/latest)
endif()

# ---------------- Host 侧：编译 atanh host 库 ----------------
file(GLOB HOST_SRC_FILES ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)

add_library(atanh_host SHARED ${HOST_SRC_FILES})

target_include_directories(atanh_host PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/include/graph
    ${ASCEND_CANN_PACKAGE_PATH}/include/ge
    ${ASCEND_CANN_PACKAGE_PATH}/include/tiling
    ${ASCEND_CANN_PACKAGE_PATH}/include/register
    ${ASCEND_CANN_PACKAGE_PATH}/include/msprof
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
)

target_link_directories(atanh_host PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/lib64
    ${ASCEND_CANN_PACKAGE_PATH}/lib64/stub
)

target_link_libraries(atanh_host PRIVATE
    c_sec
    ascendcl
    register
    graph
    ge_runner
    tiling_api
)

target_compile_options(atanh_host PRIVATE -fvisibility=hidden -fPIC)

# ---------------- Kernel 侧：通过脚本调用 CANN 工具链编译 ----------------
add_custom_target(atanh_kernel ALL
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/scripts/build_kernel.sh
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    COMMENT "Compiling AscendC kernel for atanh..."
    VERBATIM
)

add_dependencies(atanh_host atanh_kernel)
