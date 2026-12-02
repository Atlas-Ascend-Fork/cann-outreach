# op_kernel/CMakeLists.txt
# Build the add_custom kernel (Ascend C) into the operator package.

# 1. Kernel compilation options.
npu_op_kernel_options(ascendc_kernels ALL OPTIONS --save-temp-files -g)

# 2. Declare the kernel source.
#    OP_TYPE   : the registered operator type.
#    KERNEL_DIR: directory (relative to SRC_BASE) whose files are packaged.
#    KERNEL_FILE: the kernel implementation file.
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE AddCustom
    KERNEL_DIR ./
    KERNEL_FILE add_custom.cpp
)

# 3. Compile the kernel library.
#    SRC_BASE      : root of the kernel sources.
#    TILING_LIBRARY: the host-side Tiling library that provides the tiling data.
npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_SOURCE_DIR}/op_kernel/
    TILING_LIBRARY cust_optiling
)

# 4. Add the kernel library to the operator package.
npu_op_package_add(${package_name}
    LIBRARY ascendc_kernels
)
