# Host 侧 CMake 构建文件
npu_op_host_add_library(ascendc_host
    OP_TYPE AddCustom
    HOST_DIR ./
    HOST_FILE add_custom.cpp add_custom_tiling.cpp
)

npu_op_package_add(${vendor_name}
    LIBRARY ascendc_host
    JSON_FILE add_custom.json
)
