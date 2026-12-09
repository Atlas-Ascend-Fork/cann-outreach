# add_custom 算子 Kernel 侧 CMakeLists.txt
# 使用 CANN 8.5.0+ “算子工程编译拓展”模式提供的 npu_op_kernel_* 接口。

# 1、使用 npu_op_kernel_options 添加算子编译选项。
npu_op_kernel_options(ascendc_kernels ALL OPTIONS --save-temp-files -g)

# 2、使用 npu_op_kernel_sources 指定算子 Kernel 实现文件。
#    add_custom.cpp 平铺在 SRC_BASE（op_kernel/）根目录下，无需 KERNEL_DIR；
#    不指定 COMPUTE_UNIT 表示该 Kernel 对所有芯片型号生效。
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE AddCustom                  # 算子类型
    KERNEL_FILE add_custom.cpp         # Kernel 实现 cpp 文件名
)

# 3、使用 npu_op_kernel_library 编译 Kernel 库。
npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_SOURCE_DIR}/op_kernel/   # Kernel 侧源码根目录（绝对路径）
    TILING_LIBRARY cust_optiling              # 依赖的 Tiling 库（op_host 侧定义）
)

# 4、添加 Kernel 侧 library 到 package。
npu_op_package_add(${package_name}
    LIBRARY ascendc_kernels
)
