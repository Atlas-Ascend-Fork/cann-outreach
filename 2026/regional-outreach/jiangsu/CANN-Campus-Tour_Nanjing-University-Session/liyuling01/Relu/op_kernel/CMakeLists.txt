# op_kernel 构建配置：使用 bisheng 编译器编译 Ascend C 核函数
# 生成 Relu 算子的 kernel 二进制（.o），并写入算子信息描述文件

# 生成 aic-${ASCEND_COMPUTE_UNIT}-ops-info.json（kernel 编译描述信息）
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/aic-${ASCEND_COMPUTE_UNIT}-ops-info.json
"{\n"
"  \"Relu\": {\n"
"    \"kernel_srcs\": {\n"
"      \"aiv\": [\"relu.cpp\"]\n"
"    },\n"
"    \"compile_options\": {\n"
"      \"aiv\": []\n"
"    }\n"
"  }\n"
"}\n"
)

# 编译核函数 relu.cpp -> relu.o
set(RELU_KERNEL_OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/relu.o)

add_custom_command(OUTPUT ${RELU_KERNEL_OUTPUT}
    COMMAND ${BISHENG_COMPILER} -xasc -c ${CMAKE_CURRENT_SOURCE_DIR}/relu.cpp
            -o ${RELU_KERNEL_OUTPUT}
            -I${ASCEND_CANN_PACKAGE_PATH}/include
            -I${CMAKE_SOURCE_DIR}/op_host
            -DAICORE -D__DAV_C310__ -DCONFIG_NO_DEV
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/relu.cpp ${CMAKE_SOURCE_DIR}/op_host/relu_tiling.h
    COMMENT "Compiling AscendC kernel: relu.cpp (bisheng -xasc)"
    VERBATIM
)

add_custom_target(relu_kernel ALL DEPENDS ${RELU_KERNEL_OUTPUT})

# 生成 npu_supported_ops.json（算子支持信息）
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/npu_supported_ops.json
"{\n"
"  \"Relu\": true\n"
"}\n"
)

install(FILES ${RELU_KERNEL_OUTPUT}
        DESTINATION packages/vendors/${vendor_name}/op_impl/ai_core/tbe/kernel)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/aic-${ASCEND_COMPUTE_UNIT}-ops-info.json
        DESTINATION packages/vendors/${vendor_name}/op_impl/ai_core/tbe/config/${ASCEND_COMPUTE_UNIT})
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/npu_supported_ops.json
        DESTINATION packages/vendors/${vendor_name}/framework)
