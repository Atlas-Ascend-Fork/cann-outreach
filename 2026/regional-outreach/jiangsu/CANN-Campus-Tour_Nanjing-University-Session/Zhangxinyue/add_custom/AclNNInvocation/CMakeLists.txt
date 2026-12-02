cmake_minimum_required(VERSION 3.12)
project(aclinvocation)

set(CMAKE_CXX_STANDARD 14)

# CANN Toolkit 安装路径
if(NOT CANN_ROOT)
    set(CANN_ROOT /usr/local/Ascend/ascend-toolkit/latest)
endif()

include_directories(${CANN_ROOT}/include)
link_directories(${CANN_ROOT}/lib64
                 ${CANN_ROOT}/lib64/stub)

add_executable(aclinvocation src/main.cpp)
target_link_libraries(aclinvocation PRIVATE
    ascendcl
    acl_op_compiler   # 单算子执行所需
)
