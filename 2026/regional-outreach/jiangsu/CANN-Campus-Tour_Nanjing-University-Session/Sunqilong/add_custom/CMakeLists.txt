cmake_minimum_required(VERSION 3.16)
project(add_custom CXX)

# 使用 CANN 的 AscendC 算子编译工具链
# 需要先 source CANN 环境变量: . ${ASCEND_HOME}/../set_env.sh

if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()

execute_process(COMMAND bash -c "uname -m" OUTPUT_VARIABLE ARCH)

add_custom_command(OUTPUT ${CMAKE_CURRENT_SOURCE_DIR}/add_custom.o
    COMMAND bash -c "source ${ASCEND_CANN_PACKAGE_PATH}/bin/setenv.bash && \
            ccec --kernel_name=add_custom \
                 --platform=ascend910b \
                 -O2 -mllvm -cce-aicore-function-support=1 \
                 -I${ASCEND_CANN_PACKAGE_PATH}/include \
                 -c ${CMAKE_CURRENT_SOURCE_DIR}/add_custom.cpp \
                 -o ${CMAKE_CURRENT_SOURCE_DIR}/add_custom.o"
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/add_custom.cpp
    COMMENT "Compiling kernel add_custom.cpp ...")

add_executable(add_custom_host main.cpp add_custom.o)
target_include_directories(add_custom_host PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(add_custom_host PRIVATE
    ascendcl
    tiling_api
    c_sec)
