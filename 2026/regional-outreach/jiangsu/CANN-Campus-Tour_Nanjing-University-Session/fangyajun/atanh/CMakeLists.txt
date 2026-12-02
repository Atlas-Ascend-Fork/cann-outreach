cmake_minimum_required(VERSION 3.16)
project(atanh LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()

message(STATUS "CANN package path: ${ASCEND_CANN_PACKAGE_PATH}")

# ---------------- Host 侧算子库 ----------------
file(GLOB OP_HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)

add_library(atanh SHARED ${OP_HOST_SRC})
target_include_directories(atanh PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/include/graph
    ${ASCEND_CANN_PACKAGE_PATH}/include/tiling
)

target_link_libraries(atanh PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/lib64/libops_op_proto.so
    ${ASCEND_CANN_PACKAGE_PATH}/lib64/libascendcl.so
    ${ASCEND_CANN_PACKAGE_PATH}/lib64/libtilingapi_core.so
)

# ---------------- Kernel 侧算子对象 ----------------
# 使用 CANN 提供的 ascendc 编译驱动编译 AI Core kernel
file(GLOB OP_KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)

foreach(kernel_src ${OP_KERNEL_SRC})
    get_filename_component(kernel_name ${kernel_src} NAME_WE)
    set(kernel_obj ${CMAKE_CURRENT_BINARY_DIR}/${kernel_name}.o)
    add_custom_command(OUTPUT ${kernel_obj}
        COMMAND ${ASCEND_CANN_PACKAGE_PATH}/bin/ascendc
                --bank-conf=${ASCEND_CANN_PACKAGE_PATH}/data_bank_conf.ini
                -I${ASCEND_CANN_PACKAGE_PATH}/include
                -I${CMAKE_CURRENT_SOURCE_DIR}/op_host
                -o ${kernel_obj}
                ${kernel_src}
        DEPENDS ${kernel_src}
        COMMENT "Compiling AscendC kernel: ${kernel_name}"
    )
    add_custom_target(${kernel_name}_kernel ALL DEPENDS ${kernel_obj})
endforeach()

install(TARGETS atanh LIBRARY DESTINATION lib)
