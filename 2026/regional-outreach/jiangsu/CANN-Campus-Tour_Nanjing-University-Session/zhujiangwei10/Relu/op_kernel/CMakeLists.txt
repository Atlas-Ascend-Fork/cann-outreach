npu_op_kernel_options(ascendc_kernels ALL OPTIONS
    "-I${PROJECT_SOURCE_DIR}/op_host"
)

npu_op_kernel_sources(ascendc_kernels
    OP_TYPE Relu
    KERNEL_DIR .
    KERNEL_FILE relu.cpp
)

npu_op_kernel_library(ascendc_kernels
    SRC_BASE "${CMAKE_CURRENT_SOURCE_DIR}"
    TILING_LIBRARY cust_optiling
)

npu_op_package_add(${package_name} LIBRARY ascendc_kernels)
