# Ascend C 算子工程 CMakeLists.txt
cmake_minimum_required(VERSION 3.16.0)
project(add_custom)

# 参数检查
if(NOT DEFINED SOC_VERSION)
    set(SOC_VERSION "Ascend910B1")
    message(STATUS "SOC_VERSION not set, use default: ${SOC_VERSION}")
endif()
message(STATUS "SOC_VERSION=${SOC_VERSION}")

if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    message(STATUS "ASCEND_CANN_PACKAGE_PATH not set, use default: ${ASCEND_CANN_PACKAGE_PATH}")
endif()
message(STATUS "ASCEND_CANN_PACKAGE_PATH=${ASCEND_CANN_PACKAGE_PATH}")

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE "Release" CACHE STRING "build type" FORCE)

# 头文件搜索路径
include_directories(${ASCEND_CANN_PACKAGE_PATH}/include)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/host_code)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/kernel_code)

# 收集源文件
file(GLOB HOST_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/host_code/*.cpp)
file(GLOB KERNEL_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/kernel_code/*.cpp)

# Kernel 侧编译：使用 Ascend C 编译工具链（bisheng/aicpu）
execute_process(
    COMMAND python3 ${ASCEND_CANN_PACKAGE_PATH}/python/site-packages/kernel_tool/ascendc_kernel_build.py --help
    OUTPUT_QUIET ERROR_QUIET
)

add_library(cust_op_proto SHARED ${HOST_SOURCES})
target_include_directories(cust_op_proto PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/host_code)
target_link_libraries(cust_op_proto PRIVATE
    $ENV{ASCEND_HOME_PATH}/lib64/libgraph.so
    $ENV{ASCEND_HOME_PATH}/lib64/libregister.so
)

add_library(cust_op_tiling SHARED ${HOST_SOURCES})
target_include_directories(cust_op_tiling PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/host_code)
target_link_libraries(cust_op_tiling PRIVATE
    $ENV{ASCEND_HOME_PATH}/lib64/libgraph.so
    $ENV{ASCEND_HOME_PATH}/lib64/libregister.so
)

add_custom_target(kernel ALL
    COMMAND ${ASCEND_CANN_PACKAGE_PATH}/bin/bisheng
            --npu-arch=ascend9b
            -m engineering
            -O3
            ${KERNEL_SOURCES}
            -o $<TARGET_FILE_DIR:cust_op_proto>/add_custom.o
    DEPENDS ${KERNEL_SOURCES}
    COMMENT "Compiling Ascend C kernel..."
    SOURCES ${KERNEL_SOURCES}
)

# 输出目录
set_target_properties(cust_op_proto cust_op_tiling PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)
