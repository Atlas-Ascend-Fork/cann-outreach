# Host 侧：编译算子原型库与 Tiling 库
file(GLOB_RECURSE OP_HOST_SOURCES CONFIGURE_DEPENDS *.cpp)

npu_op_host_library(cust_optiling
    SOURCES ${OP_HOST_SOURCES}
)

npu_op_package_add(${package_name}
    LIBRARY cust_optiling
)
