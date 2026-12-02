# =============================================================================
# atanh 算子 Kernel 侧构建配置
# 使用 npu-compile 编译 AscendC Kernel，产出 atanh_kernel.o
# =============================================================================

set(KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/atanh_kernel.cpp)
set(KERNEL_OBJ ${OUTPUT_DIR}/atanh_kernel.o)
set(NPU_COMPILE ${ASCEND_PATH}/tools/ccec_compiler/bin/npu-compile)

add_custom_command(
  OUTPUT ${KERNEL_OBJ}
  COMMAND ${NPU_COMPILE}
    -f ${KERNEL_SRC}
    -o ${KERNEL_OBJ}
    -mcpu da_98
    -I ${CMAKE_CURRENT_SOURCE_DIR}
    -I ${CMAKE_SOURCE_DIR}/op_host
    -I ${ASCEND_PATH}/include
    -I ${ASCEND_PATH}/include/common
  DEPENDS ${KERNEL_SRC} ${CMAKE_SOURCE_DIR}/op_host/atanh_tiling.h
          ${CMAKE_SOURCE_DIR}/op_host/atanh.h
  COMMENT "Compiling atanh_kernel.cpp with npu-compile"
)

add_custom_target(atanh_kernel ALL
  DEPENDS ${KERNEL_OBJ}
)
