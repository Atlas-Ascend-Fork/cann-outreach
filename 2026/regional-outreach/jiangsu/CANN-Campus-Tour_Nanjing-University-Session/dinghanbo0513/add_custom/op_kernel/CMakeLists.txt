# add_custom_tiling.h lives in op_host/. It is a plain POD header, so it can be
# included by both the host and kernel compilation units without host-only
# dependencies.
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../op_host)

npu_op_kernel_sources(ascendc_kernels
    KERNEL_DIR ./
)

npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}
    TILING_LIBRARY cust_optiling
)

npu_op_package_add(${package_name}
    LIBRARY
        ascendc_kernels
)
