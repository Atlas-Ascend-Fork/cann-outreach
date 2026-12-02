cmake_minimum_required(VERSION 3.16.0)
project(inplace_rsqrt LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    if(DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_HOME_PATH})
    else()
        set(ASCEND_CANN_PACKAGE_PATH /usr/local/Ascend/ascend-toolkit/latest)
    endif()
endif()

message(STATUS "ASCEND_CANN_PACKAGE_PATH = ${ASCEND_CANN_PACKAGE_PATH}")

set(CANN_INCLUDE_DIR ${ASCEND_CANN_PACKAGE_PATH}/include)
set(CANN_LIB_DIR ${ASCEND_CANN_PACKAGE_PATH}/lib64)

# ---------------- Host 侧 ----------------
file(GLOB HOST_SRCS ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)

add_library(inplace_rsqrt_host SHARED ${HOST_SRCS})
target_include_directories(inplace_rsqrt_host PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CANN_INCLUDE_DIR}
)
target_link_directories(inplace_rsqrt_host PRIVATE ${CANN_LIB_DIR})
target_link_libraries(inplace_rsqrt_host PRIVATE
    register
    c_sec
    tiling_api
    platform
)

# ---------------- Kernel 侧 ----------------
find_program(BISHENG_EXEC bisheng
    HINTS ${ASCEND_CANN_PACKAGE_PATH}/compiler/ccec_compiler/bin
)

file(GLOB KERNEL_SRCS ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)

if(BISHENG_EXEC)
    message(STATUS "bisheng found: ${BISHENG_EXEC}")
    set(KERNEL_OBJS "")
    foreach(KERNEL_SRC ${KERNEL_SRCS})
        get_filename_component(KERNEL_NAME ${KERNEL_SRC} NAME_WE)
        set(KERNEL_OBJ ${CMAKE_CURRENT_BINARY_DIR}/${KERNEL_NAME}_kernel.o)
        add_custom_command(OUTPUT ${KERNEL_OBJ}
            COMMAND ${BISHENG_EXEC}
                    --cce-aicore
                    -I${CMAKE_CURRENT_SOURCE_DIR}/op_host
                    -I${CANN_INCLUDE_DIR}
                    -I${CANN_INCLUDE_DIR}/ascendc
                    -O2 -c ${KERNEL_SRC} -o ${KERNEL_OBJ}
            DEPENDS ${KERNEL_SRC}
            COMMENT "Compiling AscendC kernel ${KERNEL_NAME}.cpp"
        )
        list(APPEND KERNEL_OBJS ${KERNEL_OBJ})
    endforeach()
    add_custom_target(inplace_rsqrt_kernel ALL DEPENDS ${KERNEL_OBJS})
else()
    message(WARNING "bisheng not found, skip kernel compilation (host-only build)")
endif()

# ---------------- 打包 ----------------
add_custom_target(package ALL
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/op
    COMMAND ${CMAKE_COMMAND} -E copy_directory
            ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
            ${CMAKE_CURRENT_BINARY_DIR}/op/op_kernel
    COMMAND ${CMAKE_COMMAND} -E copy_directory
            ${CMAKE_CURRENT_SOURCE_DIR}/op_host
            ${CMAKE_CURRENT_BINARY_DIR}/op/op_host
    DEPENDS inplace_rsqrt_host
    COMMENT "Packaging op sources into build/op"
)
