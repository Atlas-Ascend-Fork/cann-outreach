# op_kernel：Kernel 侧核函数编译与打包
file(GLOB kernel_srcs ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)

npu_op_library(cust_kernels KERNEL
    ${kernel_srcs}
)

npu_op_package_add(${package_name}
    KERNEL
    cust_kernels
)
