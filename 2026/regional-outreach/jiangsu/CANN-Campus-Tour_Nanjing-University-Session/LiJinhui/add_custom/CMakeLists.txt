cmake_minimum_required(VERSION 3.16)
project(add_custom)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Ascend CANN 工具包路径（可通过 -DASCEND_PATH=... 覆盖）
if(NOT ASCEND_PATH)
    set(ASCEND_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()
if(NOT EXISTS ${ASCEND_PATH})
    message(FATAL_ERROR "Ascend CANN toolkit not found at ${ASCEND_PATH}, please set -DASCEND_PATH=<path>")
endif()

set(ASCEND_RUNTIME_DIR ${ASCEND_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/devlib)
set(ASCEND_INCLUDE_DIR ${ASCEND_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/include)

# ---------------- Host 侧：编译 op_host 为动态库 ----------------
file(GLOB HOST_SRC_FILES ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)

add_library(add_custom SHARED ${HOST_SRC_FILES})
target_include_directories(add_custom PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ASCEND_INCLUDE_DIR}
)
target_link_libraries(add_custom PRIVATE
    -L${ASCEND_RUNTIME_DIR}
    -lascendcl
    -ltiling_api
)

# ---------------- Kernel 侧：使用 ccec 编译为 AI Core 可执行目标 ----------------
set(KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/add_custom.cpp)
set(KERNEL_OBJ ${CMAKE_BINARY_DIR}/add_custom.o)

find_program(CCEC ccec
    HINTS ${ASCEND_PATH}/compiler/ccec_compiler/bin
    ${ASCEND_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/compiler/ccec_compiler/bin)

if(CCEC)
    add_custom_command(OUTPUT ${KERNEL_OBJ}
        COMMAND ${CCEC} --backend=llvm -O3 -march=ascend910
                -I ${ASCEND_INCLUDE_DIR}
                -I ${CMAKE_CURRENT_SOURCE_DIR}/op_host
                -o ${KERNEL_OBJ} ${KERNEL_SRC}
        DEPENDS ${KERNEL_SRC}
        COMMENT "Compiling kernel add_custom.cpp with ccec"
    )
else()
    # 无 ccec 时退化为语法占位目标，保证 host 侧构建可通过
    add_custom_command(OUTPUT ${KERNEL_OBJ}
        COMMAND ${CMAKE_CXX_COMPILER} -c ${KERNEL_SRC} -o ${KERNEL_OBJ} -I ${ASCEND_INCLUDE_DIR}
        DEPENDS ${KERNEL_SRC}
        COMMENT "ccec not found, compiling kernel with host compiler (placeholder)"
    )
endif()

add_custom_target(add_custom_kernel ALL DEPENDS ${KERNEL_OBJ})

install(FILES ${KERNEL_OBJ} DESTINATION ${CMAKE_INSTALL_PREFIX})
install(TARGETS add_custom DESTINATION ${CMAKE_INSTALL_PREFIX})
