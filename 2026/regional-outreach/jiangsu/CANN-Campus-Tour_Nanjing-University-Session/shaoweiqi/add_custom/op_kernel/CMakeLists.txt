# 算子内核模块 (op_kernel)
# AscendC kernel 由 build.sh 调用 npu-compile (或 msopdebug) 编译为 .o 文件,
# 此处记录内核源码并声明其存在, 供构建流程引用。
set(ADD_CUSTOM_KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/add_custom.cpp)

if(NOT EXISTS ${ADD_CUSTOM_KERNEL_SRC})
    message(FATAL_ERROR "未找到内核源码: ${ADD_CUSTOM_KERNEL_SRC}")
endif()

message(STATUS "add_custom 内核源码: ${ADD_CUSTOM_KERNEL_SRC}")
message(STATUS "  (内核由 build.sh 通过 npu-compile 编译为 .o)")
