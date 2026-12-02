# op_kernel 侧构建: 使用 CANN 自带 ccec 交叉编译 Ascend C 核函数为目标 AI Core 二进制。
file(GLOB KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)

# ccec 核心架构参数按目标芯片选择 (可用 -DCCE_AICORE_ARCH=... 覆盖):
#   ascend910  系列 -> dav-c100
#   ascend310p 系列 -> dav-m200
#   ascend910b 系列 -> dav-c220-vec (默认)
if(NOT DEFINED CCE_AICORE_ARCH)
    set(CCE_AICORE_ARCH "dav-c220-vec")
endif()

find_program(CCEC_EXECUTABLE ccec PATHS ${ASCEND_CCEC_COMPILER_PATH} NO_DEFAULT_PATH)

if(CCEC_EXECUTABLE)
    set(KERNEL_OBJ ${ASCEND_AUTOGEN_PATH}/gcd123.o)
    add_custom_target(gcd123_kernel ALL
        COMMAND ${CMAKE_COMMAND} -E make_directory ${ASCEND_AUTOGEN_PATH}
        COMMAND ${CCEC_EXECUTABLE} -x cce -O2 -std=c++17
                --cce-aicore-arch=${CCE_AICORE_ARCH}
                -I${CMAKE_CURRENT_SOURCE_DIR}
                -I${CMAKE_CURRENT_SOURCE_DIR}/../op_host
                -o ${KERNEL_OBJ}
                ${KERNEL_SRC}
        DEPENDS ${KERNEL_SRC}
        COMMENT "ccec compiling gcd123 kernel for ${CCE_AICORE_ARCH}"
    )
    install(FILES ${KERNEL_OBJ}
            DESTINATION packages/vendors/${vendor_name}/op_impl/ai_core/tbe/kernel/${ASCEND_COMPUTE_UNIT}
            OPTIONAL)
else()
    message(WARNING "ccec not found under ${ASCEND_CCEC_COMPILER_PATH}; "
                    "skip kernel binary compile, kernel source will be installed for the JIT flow.")
endif()

# kernel 源码一并安装, 供运行时源码编译 (JIT) 流程使用。
install(FILES ${KERNEL_SRC}
        DESTINATION packages/vendors/${vendor_name}/op_impl/ai_core/tbe/impl/gcd123)
