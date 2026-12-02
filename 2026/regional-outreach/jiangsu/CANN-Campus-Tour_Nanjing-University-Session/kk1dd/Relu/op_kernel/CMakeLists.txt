npu_op_kernel_sources(relu_kernels OP_TYPE Relu KERNEL_DIR ./ KERNEL_FILE relu.cpp)
npu_op_kernel_library(relu_kernels SRC_BASE "${CMAKE_CURRENT_SOURCE_DIR}" TILING_LIBRARY cust_optiling)
npu_op_package_add(${package_name} LIBRARY relu_kernels)
