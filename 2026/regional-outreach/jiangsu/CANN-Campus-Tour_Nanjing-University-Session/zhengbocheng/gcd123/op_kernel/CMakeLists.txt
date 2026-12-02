# ============================================================================
# Gcd123 op_kernel 构建配置
# 产物：AICore kernel 目标文件 ${CUST_OP_NAME}_kernel.o
# 工具链：CANN bisheng（AscendC 设备侧编译器）
# ============================================================================
set(CUST_OP_NAME "gcd123")

set(BISHENG_COMPILER ${ASCEND_HOME_PATH}/tools/bisheng/bin/bisheng)

include_directories(
    ${ASCEND_HOME_PATH}/include
    ${ASCEND_HOME_PATH}/tools/bisheng/include
    ${CMAKE_CURRENT_SOURCE_DIR}
)

file(GLOB KERNEL_SOURCE_FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/${CUST_OP_NAME}/*.cpp
)

set(KERNEL_OBJECT ${CMAKE_CURRENT_BINARY_DIR}/${CUST_OP_NAME}_kernel.o)

add_custom_command(
    OUTPUT ${KERNEL_OBJECT}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}
    COMMAND ${BASHENG_COMPILER} -x c++ -c
            ${KERNEL_SOURCE_FILES}
            -o ${KERNEL_OBJECT}
            -I ${ASCEND_HOME_PATH}/include
            -I ${ASCEND_HOME_PATH}/tools/bisheng/include
            -I ${CMAKE_CURRENT_SOURCE_DIR}
            -O2
    DEPENDS ${KERNEL_SOURCE_FILES}
    COMMENT "Compiling ${CUST_OP_NAME} kernel (AscendC / bisheng)"
)

add_custom_target(${CUST_OP_NAME}_kernel ALL DEPENDS ${KERNEL_OBJECT})

# 将 kernel 目标文件拷贝到输出目录
add_custom_command(TARGET ${CUST_OP_NAME}_kernel POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_INSTALL_PREFIX}/kernel
    COMMAND ${CMAKE_COMMAND} -E copy ${KERNEL_OBJECT} ${CMAKE_INSTALL_PREFIX}/kernel/
)

install(FILES ${KERNEL_OBJECT} DESTINATION kernel)
