cmake_minimum_required(VERSION 3.13)
project(relu_custom LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if (NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest" CACHE STRING "CANN包安装路径")
endif()

if (NOT DEFINED SOC_VERSION)
    set(SOC_VERSION "ascend910b" CACHE STRING "AI处理器型号，如 ascend910b")
endif()

message(STATUS "SOC_VERSION: ${SOC_VERSION}")
message(STATUS "ASCEND_CANN_PACKAGE_PATH: ${ASCEND_CANN_PACKAGE_PATH}")

file(GLOB HOST_SRC   ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)
file(GLOB KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)

# ---------------- Host侧：编译为算子host动态库 ----------------
add_library(${PROJECT_NAME}_host SHARED ${HOST_SRC})
target_include_directories(${PROJECT_NAME}_host PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
)
target_link_directories(${PROJECT_NAME}_host PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/lib64
)
target_link_libraries(${PROJECT_NAME}_host PRIVATE
    ascendcl
    graph
    register
)

# ---------------- Kernel侧：调用ccec编译核函数目标 ----------------
add_custom_command(OUTPUT ${PROJECT_NAME}_kernel.o
    COMMAND ${ASCEND_CANN_PACKAGE_PATH}/bin/ccec
            --soc=${SOC_VERSION}
            -I${ASCEND_CANN_PACKAGE_PATH}/include
            -I${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
            -o ${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}_kernel.o
            ${KERNEL_SRC}
    DEPENDS ${KERNEL_SRC}
    COMMENT "Compiling AscendC kernel (${PROJECT_NAME})"
)
add_custom_target(${PROJECT_NAME}_kernel ALL DEPENDS ${PROJECT_NAME}_kernel.o)
