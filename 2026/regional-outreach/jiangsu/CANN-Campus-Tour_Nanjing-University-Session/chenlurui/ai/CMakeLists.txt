# =============================================================================
# add_custom 算子构建配置
#
#   目标:
#     - 由 op_host/add_custom.tiling 生成 Tiling 头文件 add_custom_tiling.h
#     - Host 侧：编译 op_host/default/op_proto.cpp -> libop_proto.so
#     - Kernel 侧：用 ccec 编译 op_kernel/add_custom.cc -> add_custom.o（按 ARCH）
#     - 打包算子到 out/{opproto,tiling,kernel}
#
#   配置项（可用 -D 覆盖）:
#     - OP_NAME      : 算子名（默认 add_custom）
#     - ARCH         : 目标架构（默认 ascend910b）
#     - TOOLKIT_HOME : CANN toolkit 路径（默认取环境变量 ASCEND_HOME_PATH/ASCEND_HOME）
# =============================================================================
cmake_minimum_required(VERSION 3.13)
project(add_custom CXX)

set(OP_NAME "add_custom" CACHE STRING "Operator name")
set(ARCH "ascend910b" CACHE STRING "Target architecture (e.g. ascend910b, ascend310b)")

# -----------------------------------------------------------------------------
# 定位 CANN toolkit
# -----------------------------------------------------------------------------
if(NOT DEFINED TOOLKIT_HOME)
  if(DEFINED ENV{ASCEND_HOME_PATH})
    set(TOOLKIT_HOME $ENV{ASCEND_HOME_PATH})
  elseif(DEFINED ENV{ASCEND_HOME})
    set(TOOLKIT_HOME $ENV{ASCEND_HOME})
  else()
    message(FATAL_ERROR
      "TOOLKIT_HOME 未指定。请通过 -DTOOLKIT_HOME=<path> 传入，"
      "或设置环境变量 ASCEND_HOME / ASCEND_HOME_PATH。")
  endif()
endif()

set(CANN_INCLUDE   "${TOOLKIT_HOME}/include")
set(CANN_LIB       "${TOOLKIT_HOME}/lib64")
set(CCEC_COMPILER  "${TOOLKIT_HOME}/tools/ccec_compiler/bin/ccec")

message(STATUS "OP_NAME      : ${OP_NAME}")
message(STATUS "ARCH         : ${ARCH}")
message(STATUS "TOOLKIT_HOME : ${TOOLKIT_HOME}")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# -----------------------------------------------------------------------------
# 1) 由 add_custom.tiling 生成 Tiling 头文件 add_custom_tiling.h
#    （.tiling 文件本身为完整 C++ 头文件内容，直接复制为头文件即可，
#      供 host 侧与 kernel 侧共同包含，保证 Tiling 布局一致）
# -----------------------------------------------------------------------------
set(GEN_DIR    "${CMAKE_BINARY_DIR}/generated")
set(TILING_SRC "${CMAKE_SOURCE_DIR}/op_host/add_custom.tiling")
set(TILING_HDR "${GEN_DIR}/add_custom_tiling.h")
file(MAKE_DIRECTORY ${GEN_DIR})

add_custom_command(
  OUTPUT  ${TILING_HDR}
  COMMAND ${CMAKE_COMMAND} -E copy_if_different ${TILING_SRC} ${TILING_HDR}
  DEPENDS ${TILING_SRC}
  COMMENT "Generating ${TILING_HDR} from add_custom.tiling"
)
add_custom_target(add_custom_tiling_header DEPENDS ${TILING_HDR})

# -----------------------------------------------------------------------------
# 2) Host 侧：编译 op_proto.cpp -> libop_proto.so
# -----------------------------------------------------------------------------
add_library(op_proto SHARED
  ${CMAKE_SOURCE_DIR}/op_host/default/op_proto.cpp
)
add_dependencies(op_proto add_custom_tiling_header)
target_include_directories(op_proto PRIVATE
  ${CANN_INCLUDE}
  ${GEN_DIR}
)
if(EXISTS "${CANN_LIB}")
  target_link_directories(op_proto PRIVATE ${CANN_LIB})
endif()
# 链接 CANN host 依赖（Tiling 运行时 / ACL 等；具体库名随 CANN 版本可能微调）
target_link_libraries(op_proto PRIVATE
  tiling
  acl
)
set_target_properties(op_proto PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/opproto
)

# -----------------------------------------------------------------------------
# 3) Kernel 侧：用 ccec 编译 add_custom.cc -> add_custom.o（按 ARCH）
# -----------------------------------------------------------------------------
file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/kernel)
set(KERNEL_SRC "${CMAKE_SOURCE_DIR}/op_kernel/add_custom.cc")
set(KERNEL_OBJ "${CMAKE_BINARY_DIR}/kernel/${OP_NAME}.o")

add_custom_command(
  OUTPUT  ${KERNEL_OBJ}
  COMMAND ${CCEC_COMPILER}
          --kernel-name=AddCustom
          --input ${KERNEL_SRC}
          --output ${KERNEL_OBJ}
          --arch=${ARCH}
          --soc_version=${ARCH}
          --fastbuild
          -I${CANN_INCLUDE}
          -I${GEN_DIR}
  DEPENDS ${KERNEL_SRC} ${TILING_HDR}
  COMMENT "Compiling kernel ${OP_NAME}.cc (arch=${ARCH})"
)
add_custom_target(add_custom_kernel DEPENDS ${KERNEL_OBJ})

# -----------------------------------------------------------------------------
# 4) 打包算子：out/{opproto,tiling,kernel}
# -----------------------------------------------------------------------------
set(OUT_DIR "${CMAKE_BINARY_DIR}/out")
add_custom_target(package_all ALL
  COMMAND ${CMAKE_COMMAND} -E make_directory ${OUT_DIR}/opproto
  COMMAND ${CMAKE_COMMAND} -E make_directory ${OUT_DIR}/tiling
  COMMAND ${CMAKE_COMMAND} -E make_directory ${OUT_DIR}/kernel
  COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_BINARY_DIR}/opproto/libop_proto.so ${OUT_DIR}/opproto/
  COMMAND ${CMAKE_COMMAND} -E copy ${TILING_HDR} ${OUT_DIR}/tiling/
  COMMAND ${CMAKE_COMMAND} -E copy ${TILING_SRC} ${OUT_DIR}/tiling/
  COMMAND ${CMAKE_COMMAND} -E copy ${KERNEL_OBJ} ${OUT_DIR}/kernel/
  DEPENDS op_proto add_custom_kernel
  COMMENT "Packaging operator into ${OUT_DIR}"
)
