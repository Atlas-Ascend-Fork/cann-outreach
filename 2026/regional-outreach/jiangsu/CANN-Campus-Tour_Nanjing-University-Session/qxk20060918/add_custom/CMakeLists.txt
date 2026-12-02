cmake_minimum_required(VERSION 3.16)
project(add_custom)

set(CMAKE_CXX_STANDARD 14)

# AscendC operator project
set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest" CACHE STRING "CANN package path")
execute_process(COMMAND bash -c "source ${ASCEND_CANN_PACKAGE_PATH}/bin/setenv.bash 2>/dev/null; echo $ASCEND_HOME_PATH"
                OUTPUT_VARIABLE ASCEND_HOME_PATH OUTPUT_STRIP_TRAILING_WHITESPACE)

set(KERNEL_SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel)
file(GLOB KERNEL_SRC_FILES ${KERNEL_SRC_DIR}/*.cpp)

set(ASCEND_KERNEL_SRC "")
foreach(SRC ${KERNEL_SRC_FILES})
    set(ASCEND_KERNEL_SRC "${ASCEND_KERNEL_SRC} ${SRC}")
endforeach()

file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/op_kernel)
add_custom_command(
    OUTPUT ${CMAKE_BINARY_DIR}/op_kernel/add_custom
    COMMAND bash -c "source ${ASCEND_CANN_PACKAGE_PATH}/bin/setenv.bash; cd ${CMAKE_BINARY_DIR}/op_kernel && ccec ${ASCEND_KERNEL_SRC} -L . -ladd_custom -lstdc++ -I ${ASCEND_HOME_PATH}/include -I ${KERNEL_SRC_DIR} --cce-aicore-arch=ascend910b1 -march=ascend910b1 -O3 -std=c++17"
    DEPENDS ${KERNEL_SRC_FILES}
    COMMENT "building kernel add_custom"
)
add_custom_target(add_custom_kernel ALL DEPENDS ${CMAKE_BINARY_DIR}/op_kernel/add_custom)

file(GLOB HOST_SRC_FILES ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)
add_library(cust_op_kernels SHARED ${HOST_SRC_FILES})
add_dependencies(cust_op_kernels add_custom_kernel)

target_include_directories(cust_op_kernels PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${ASCEND_HOME_PATH}/include
)

target_link_libraries(cust_op_kernels PRIVATE
    ${ASCEND_HOME_PATH}/lib64/libascendcl.so
    ${ASCEND_HOME_PATH}/lib64/libruntime.so
    ${ASCEND_HOME_PATH}/lib64/libtilingapi.a
)
