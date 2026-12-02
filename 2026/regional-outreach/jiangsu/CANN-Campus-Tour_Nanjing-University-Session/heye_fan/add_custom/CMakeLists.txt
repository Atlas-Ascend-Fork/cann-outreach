# add_custom 算子构建配置
# 依赖 CANN 软件包（可通过环境变量 ASCEND_HOME_PATH 指定安装路径）
cmake_minimum_required(VERSION 3.16)
project(add_custom)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE "Release")

# ---------------- 定位 CANN 软件包 ----------------
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    if(DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_HOME_PATH})
    else()
        set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    endif()
endif()
message(STATUS "CANN package path: ${ASCEND_CANN_PACKAGE_PATH}")

set(OP_TYPE "add_custom")
set(HOST_TARGET ${OP_TYPE}_host)     # Host 侧算子库
set(KERNEL_TARGET ${OP_TYPE}_kernel) # Kernel 侧算子库

# ---------------- Host 侧编译 ----------------
file(GLOB_RECURSE OP_HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)
add_library(${HOST_TARGET} SHARED ${OP_HOST_SRC})

target_include_directories(${HOST_TARGET} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/include/tikcpp
)

target_link_directories(${HOST_TARGET} PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/lib64
)

target_link_libraries(${HOST_TARGET} PRIVATE
    ascendcl
    tilingservices
)

# ---------------- Kernel 侧编译 ----------------
file(GLOB_RECURSE OP_KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)
add_library(${KERNEL_TARGET} SHARED ${OP_KERNEL_SRC})

target_include_directories(${KERNEL_TARGET} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/include/tikcpp
)

# ---------------- 安装：部署为自定义算子包 ----------------
# 将 Host 侧算子库安装到 CANN 自定义算子目录，供图执行引擎加载
install(TARGETS ${HOST_TARGET}
        LIBRARY DESTINATION ${CMAKE_INSTALL_PREFIX}/lib
        ARCHIVE DESTINATION ${CMAKE_INSTALL_PREFIX}/lib)
