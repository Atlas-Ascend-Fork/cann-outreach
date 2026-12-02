# Kernel-side build: compile gcd123.cpp into the operator binary.
#
# OP_TYPE Gcd123 corresponds to the kernel file gcd123.cpp. The header in
# op_host/ is shared with the Host side through a relative include.
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE Gcd123
    KERNEL_DIR ./
    KERNEL_FILE gcd123.cpp
)

npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_SOURCE_DIR}/op_kernel/
    TILING_LIBRARY cust_optiling
)

npu_op_package_add(${package_name}
    LIBRARY ascendc_kernels
)
