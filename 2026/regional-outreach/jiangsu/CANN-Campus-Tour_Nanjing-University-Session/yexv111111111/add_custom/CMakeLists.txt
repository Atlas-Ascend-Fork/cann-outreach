cmake_minimum_required(VERSION 3.5.1)
project(add_custom_host)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()

file(GLOB SRC_FILES "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")

add_library(cust_op_manager SHARED ${SRC_FILES})

target_include_directories(cust_op_manager PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../op_kernel
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/include/graph
    ${ASCEND_CANN_PACKAGE_PATH}/include/ge
)

target_compile_definitions(cust_op_manager PRIVATE
    $<$<CONFIG:Debug>:_DEBUG>
)

target_link_directories(cust_op_manager PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/lib64
)

target_link_libraries(cust_op_manager PRIVATE
    graph
    base
    platform
)

install(TARGETS cust_op_manager
        LIBRARY DESTINATION lib)
