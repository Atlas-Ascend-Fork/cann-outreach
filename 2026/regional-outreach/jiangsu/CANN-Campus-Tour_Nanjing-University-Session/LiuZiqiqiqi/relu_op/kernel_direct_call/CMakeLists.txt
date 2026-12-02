cmake_minimum_required(VERSION 3.13)

# CANN 工具链路径，默认取 latest 软链；
# 编译时可通过 -DCANN_PATH=/usr/local/Ascend/ascend-toolkit/<version> 覆盖
if(NOT DEFINED CANN_PATH)
    set(CANN_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()

# AscendC 核函数使用 CANN 自带的 AscendC nvcc 编译
set(CMAKE_CXX_COMPILER ${CANN_PATH}/bin/nvcc)

project(ReluDirectCall LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)

# CANN 8 与 CANN 7 的头文件目录略有差异，全部加入，缺失的目录无副作用
include_directories(
    ${CANN_PATH}/include
    ${CANN_PATH}/include/kernel_operator
    ${CANN_PATH}/ascendc/include
)

link_directories(${CANN_PATH}/lib64)

add_executable(relu_main
    main.cpp
    ../op_kernel/relu.cpp
)

# 强制 nvcc 以 C++ 模式编译
target_compile_options(relu_main PRIVATE "SHELL:-x c++")
target_include_directories(relu_main PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../op_kernel
)
# tikcomm 提供 InitAscendC / CopyDataToDevice 等核函数调用辅助接口
target_link_libraries(relu_main PRIVATE ascendcl tikcomm)
