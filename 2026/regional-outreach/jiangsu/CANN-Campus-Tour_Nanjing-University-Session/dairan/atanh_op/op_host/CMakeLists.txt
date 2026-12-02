# =============================================================================
# atanh 算子 Host 侧构建配置
# 产出：MyAtanh_op_host.so（算子注册、InferShape、Tiling 及 proto 编译产物）
# =============================================================================

# ---------------------------------------------------------------------------
# 编译 proto：atanh.proto -> atanh.pb.cc / atanh.pb.h
# ---------------------------------------------------------------------------
set(PROTO_SRC ${CMAKE_CURRENT_SOURCE_DIR}/proto/atanh.proto)
set(PROTO_OUT_DIR ${CMAKE_CURRENT_BINARY_DIR}/proto)
file(MAKE_DIRECTORY ${PROTO_OUT_DIR})

add_custom_command(
  OUTPUT ${PROTO_OUT_DIR}/atanh.pb.cc ${PROTO_OUT_DIR}/atanh.pb.h
  COMMAND protoc
    --proto_path=${CMAKE_CURRENT_SOURCE_DIR}
    --proto_path=${ASCEND_PATH}/include
    --cpp_out=${PROTO_OUT_DIR}
    ${PROTO_SRC}
  DEPENDS ${PROTO_SRC}
  COMMENT "Compiling atanh.proto"
)

# ---------------------------------------------------------------------------
# Host 侧库
# ---------------------------------------------------------------------------
file(GLOB HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)

add_library(MyAtanh_op_host SHARED
  ${HOST_SRC}
  ${PROTO_OUT_DIR}/atanh.pb.cc
)

target_include_directories(MyAtanh_op_host PRIVATE
  ${PROTO_OUT_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${ASCEND_PATH}/include
  ${ASCEND_PATH}/include/common
)

target_link_libraries(MyAtanh_op_host
  ${ASCEND_PATH}/lib64/libopdef_api.so
  ${ASCEND_PATH}/lib64/libtiling_api.so
  ${ASCEND_PATH}/lib64/libge_common.so
  ${ASCEND_PATH}/lib64/libproto_message.so
)

set_target_properties(MyAtanh_op_host PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY ${OUTPUT_DIR}
)
