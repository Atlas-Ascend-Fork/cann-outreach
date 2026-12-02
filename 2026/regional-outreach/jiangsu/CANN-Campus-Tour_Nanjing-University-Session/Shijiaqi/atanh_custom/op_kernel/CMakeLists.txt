file(GLOB_RECURSE KERNEL_SRC "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")

# 使用 AscendC 自带的 build_kernel 宏编译 AiCore Kernel
ascendc_library(atanh_kernel SHARED ${KERNEL_SRC})

install(TARGETS atanh_kernel
        LIBRARY DESTINATION op_impl/built-in/ai_core/tbe/op_kernel)
