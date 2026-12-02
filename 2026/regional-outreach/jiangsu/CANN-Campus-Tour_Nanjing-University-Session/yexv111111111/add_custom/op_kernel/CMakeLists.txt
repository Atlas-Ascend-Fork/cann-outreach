cmake_minimum_required(VERSION 3.5.1)
project(add_custom_kernel)

if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()

file(GLOB SRC_FILES "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")

add_library(ops_kernel_add_custom SHARED ${SRC_FILES})

target_include_directories(ops_kernel_add_custom PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${ASCEND_CANN_PACKAGE_PATH}/include
)

target_compile_definitions(ops_kernel_add_custom PRIVATE
    ASCENDC_CPU_DEBUG
)

install(TARGETS ops_kernel_add_custom
        LIBRARY DESTINATION lib)
