# Kernel 侧构建配置: 使用 CCE 编译器编译 Ascend C Kernel
cmake_minimum_required(VERSION 3.13)
project(atanh_kernel CXX)

if(NOT DEFINED ASCEND_HOME_PATH)
  if(DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
  else()
    set(ASCEND_HOME_PATH "/usr/local/Ascend/ascend-toolkit/latest")
  endif()
endif()

set(KERNEL_NAME atanh)
set(KERNEL_ARCH ascend910b)  # 目标芯片架构, 可按需修改为 ascend310b/ascend910 等

add_custom_command(
  OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${KERNEL_NAME}.kernel
  COMMAND ${ASCEND_HOME_PATH}/bin/ccec
          --ccec-ascendc-only
          --ccec-kernel-arch=${KERNEL_ARCH}
          ${CMAKE_CURRENT_SOURCE_DIR}/${KERNEL_NAME}.cc
          --ccec-ccbin=${CMAKE_CXX_COMPILER}
          --ccec-kernel-output-name=${KERNEL_NAME}
          -o ${CMAKE_CURRENT_BINARY_DIR}/${KERNEL_NAME}.kernel
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${KERNEL_NAME}.cc
          ${CMAKE_CURRENT_SOURCE_DIR}/../op_host/atanh_tiling.h
  COMMENT "使用 ccec 编译 Ascend C Kernel: ${KERNEL_NAME}.cc"
)

add_custom_target(${KERNEL_NAME}_kernel ALL
  DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${KERNEL_NAME}.kernel
)
