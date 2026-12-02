# 手工编译 kernel 对象的备选方案
# op-build 打包流程中 kernel 由 op-build 自动编译, 本文件供独立验证
set(OP_KERNEL_SO AddCustomKernel)

add_library(${OP_KERNEL_SO} OBJECT add_custom.cpp)
set_target_properties(${OP_KERNEL_SO} PROPERTIES POSITION_INDEPENDENT_CODE ON)

# 以 910B (A2) 为例; 其他芯片 (310P 等) 请替换 -mcpu
target_compile_options(${OP_KERNEL_SO} PRIVATE
    -std=c++14
    -mcpu=da_3510
    -mllvm -vcmem=128K
    -mllvm -mpcmem=512K
    -mllvm -wpp=on
    -mllvm -enable-cpasync-verify
    -Wno-error
)
target_include_directories(${OP_KERNEL_SO} PRIVATE ${ASCEND_HOME_INCLUDE})
