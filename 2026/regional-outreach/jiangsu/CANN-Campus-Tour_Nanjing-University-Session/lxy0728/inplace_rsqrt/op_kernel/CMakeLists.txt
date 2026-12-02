# InplaceRsqrt 算子 Kernel 侧编译配置
# 使用 CANN 提供的 ccec_compiler 编译 AscendC Kernel，并用 ccexec 打包为 .bin

set(KERNEL_SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/inplace_rsqrt_kernel.cpp)
set(KERNEL_OBJECT ${CMAKE_BINARY_DIR}/inplace_rsqrt_kernel.o)
set(KERNEL_BINARY ${CMAKE_BINARY_DIR}/inplace_rsqrt_kernel.bin)

if(CCEC_COMPILER)
  add_custom_command(
    OUTPUT ${KERNEL_BINARY}
    # 1) 编译 AscendC Kernel 源文件为目标文件
    COMMAND ${CCEC_COMPILER}
            -x ccec
            -I${CANN_INCLUDE_DIR}
            -I${CANN_INCLUDE_DIR}/tiling
            -I${CMAKE_SOURCE_DIR}/op_host
            -c ${KERNEL_SOURCE}
            -o ${KERNEL_OBJECT}
    # 2) 将目标文件打包为 Kernel 二进制
    COMMAND ${CCEXEC} -c ${KERNEL_OBJECT} ${KERNEL_BINARY}
    DEPENDS ${KERNEL_SOURCE}
    COMMENT "Building InplaceRsqrt kernel (ccec_compiler -> ccexec)"
    VERBATIM
  )
  add_custom_target(inplace_rsqrt_kernel ALL DEPENDS ${KERNEL_BINARY})
else()
  message(WARNING
    "ccec_compiler not found under CANN_PATH; "
    "InplaceRsqrt kernel will NOT be built. Check CANN environment.")
endif()
