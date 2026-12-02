# AddCustom 核函数（Kernel）侧 CMakeLists.txt
# 指定核函数源码并编译核函数库

# 1. 指定核函数（Kernel）源码
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE AddCustom                 # 算子类型
    KERNEL_DIR ./                     # 核函数（Kernel）源码目录（含头文件整体打包进算子包）
    KERNEL_FILE add_custom.cpp        # 核函数（Kernel）实现文件名
)

# 2. 编译核函数（Kernel）库
npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}
    TILING_LIBRARY cust_optiling      # 依赖的 Tiling 库
)

# 3. 添加核函数（Kernel）库到 package
npu_op_package_add(${vendor_name}
    LIBRARY ascendc_kernels
)
