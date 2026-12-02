# op_kernel：设备侧算子编译，使用 ccec 编译器生成算子目标文件
set(KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/add_custom.cpp)
set(KERNEL_OBJ ${CMAKE_BINARY_DIR}/add_custom.o)

# 算子目标芯片型号，默认 Ascend910B；可通过 -DSOC_VERSION=Ascend310P3 等覆盖
if(NOT DEFINED SOC_VERSION)
    set(SOC_VERSION "Ascend910B")
endif()

add_custom_command(
    OUTPUT ${KERNEL_OBJ}
    COMMAND ccec -c --target=${SOC_VERSION}
            -I${ASCEND_HOME_PATH}/include
            -o ${KERNEL_OBJ} ${KERNEL_SRC}
    DEPENDS ${KERNEL_SRC}
    COMMENT "ccec compiling add_custom.cpp for ${SOC_VERSION}"
    VERBATIM
)
add_custom_target(add_custom_kernel ALL DEPENDS ${KERNEL_OBJ})
