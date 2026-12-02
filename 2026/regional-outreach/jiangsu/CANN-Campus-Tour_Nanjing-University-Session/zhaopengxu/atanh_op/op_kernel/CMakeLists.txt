# op_kernel：AscendC kernel，编译为设备侧 .so
# 产物名必须为 atanh.so（小写算子名），运行时按此名加载
set(SRC_FILES atanh_ascendc.cpp)

set(CMAKE_CXX_STANDARD 17)
add_compile_options(-Wno-deprecated-declarations -fPIC -shared)
include_directories(
  ${ASCEND_INSTALL_PATH}/ascendc/include/kernels
  ${CMAKE_CURRENT_SOURCE_DIR}
)

add_library(atanh SHARED ${SRC_FILES})
set_target_properties(atanh PROPERTIES PREFIX "")
set_target_properties(atanh PROPERTIES SUFFIX ".so")
target_link_libraries(atanh ${ASCEND_INSTALL_PATH}/ascendc/lib64/libascendc.so)
