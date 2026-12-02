aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR} ops_srcs)

# 1、使用npu_op_code_gen生成aclnn单算子调用代码、入图所需的原型定义代码等
npu_op_code_gen(
    SRC ${ops_srcs}                                   # Host侧实现文件集合
    PACKAGE ${package_name}                           # 与npu_op_package的package_name对应
    COMPILE_OPTIONS -g                                # 编译选项
    OUT_DIR ${ASCEND_AUTOGEN_PATH}                    # 指定生成文件的保存路径
)

# 2、单算子调用场景，使用npu_op_library编译aclnn单算子调用库
file(GLOB autogen_aclnn_src ${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp)
set_source_files_properties(${autogen_aclnn_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_opapi ACLNN
    ${autogen_aclnn_src}
)
target_compile_options(cust_opapi PRIVATE -fvisibility=hidden)

# 3、算子入图场景，使用npu_op_library编译算子入图所需的算子原型库
file(GLOB proto_src ${ASCEND_AUTOGEN_PATH}/op_proto.cc)
set_source_files_properties(${proto_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_op_proto GRAPH
    ${ops_srcs}
    ${proto_src}
)
target_compile_options(cust_op_proto PRIVATE -fvisibility=hidden)

# 4、使用npu_op_library编译Tiling相关库
file(GLOB fallback_src ${ASCEND_AUTOGEN_PATH}/fallback_*.cpp)
set_source_files_properties(${fallback_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_optiling TILING
    ${ops_srcs}
    ${fallback_src}
)
target_compile_options(cust_optiling PRIVATE -fvisibility=hidden)

# 5、使用npu_op_package_add添加上述Host侧库至对应package中
npu_op_package_add(${package_name}
    LIBRARY
        cust_optiling
        cust_opapi
        cust_op_proto
)
