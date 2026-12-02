# 为每个算子构建两个产物：
#   lib<op>.so        —— op_host（算子注册、shape 推导、tiling）
#   lib<op>_kernel.so —— op_kernel（AI Core 上运行的 kernel，用 CCE 编译）
# 产物输出到 build_out/，部署方式见 README.md

function(build_one_op OP_NAME)
    set(HOST_SRCS "")
    file(GLOB HOST_SRCS "${CMAKE_SOURCE_DIR}/ops/${OP_NAME}/op_host/*.cpp")
    file(GLOB KERNEL_SRCS "${CMAKE_SOURCE_DIR}/ops/${OP_NAME}/op_kernel/*.cpp")

    if(NOT HOST_SRCS OR NOT KERNEL_SRCS)
        message(FATAL_ERROR "op ${OP_NAME} 缺少 op_host 或 op_kernel 源文件")
    endif()

    # ---------- host 侧 ----------
    add_library(${OP_NAME} SHARED ${HOST_SRCS})
    target_include_directories(${OP_NAME} PRIVATE
        ${ASCEND_CANN_PACKAGE_PATH}/include
        ${ASCEND_CANN_PACKAGE_PATH}/include/graph
        ${ASCEND_CANN_PACKAGE_PATH}/include/ge
        ${ASCEND_CANN_PACKAGE_PATH}/include/register
    )
    target_link_directories(${OP_NAME} PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/lib64)

    # ---------- kernel 侧 ----------
    add_library(${OP_NAME}_kernel SHARED ${KERNEL_SRCS})
    target_include_directories(${OP_NAME}_kernel PRIVATE
        ${CMAKE_SOURCE_DIR}/ops/${OP_NAME}/op_host
        ${ASCEND_CANN_PACKAGE_PATH}/include
    )
    target_compile_options(${OP_NAME}_kernel PRIVATE
        -x cce
        -march=${SOC_VERSION}
        -mllvm -cce-aicore-addr-transform
        -Wno-program-invoked-recursively
    )
endfunction()

function(add_custom_ops OPS)
    foreach(OP ${OPS})
        build_one_op(${OP})
    endforeach()
    set_target_properties(${OPS} PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
    )
    foreach(OP ${OPS})
        set_target_properties(${OP}_kernel PROPERTIES
            LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
        )
    endforeach()
endfunction()
