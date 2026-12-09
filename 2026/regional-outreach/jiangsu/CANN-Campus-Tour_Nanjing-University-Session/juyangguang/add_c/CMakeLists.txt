cmake_minimum_required(VERSION 3.10)
project(add_custom CXX)

# ------------------------------------------------------------------
# add_custom 算子 CMake 构建（可选方式，也可直接用 build.sh）
#
# 构建:
#   source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
#   cmake -B build -S .
#   cmake --build build
# 输出:
#   build/add_custom.o
# ------------------------------------------------------------------

set(CMAKE_CXX_STANDARD 17)

if(DEFINED ENV{ASCEND_HOME})
    set(ASCEND_HOME_PATH $ENV{ASCEND_HOME})
else()
    set(ASCEND_HOME_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()

set(CCEC_COMPILER "${ASCEND_HOME_PATH}/compiler/ccec_compiler/bin/ccec")

message(STATUS "ASCEND_HOME : ${ASCEND_HOME_PATH}")
message(STATUS "CCEC 编译器 : ${CCEC_COMPILER}")

add_custom_target(add_custom
    COMMAND ${CCEC_COMPILER}
            ${CMAKE_SOURCE_DIR}/add_custom.cpp
            -o ${CMAKE_BINARY_DIR}/add_custom.o
            --std=c++17
            --device=ascend
    DEPENDS ${CMAKE_SOURCE_DIR}/add_custom.cpp
    COMMENT "编译 Ascend C 算子 add_custom ..."
    VERBATIM
)
