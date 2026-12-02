# op_host：编译 Host 侧 Tiling + 算子注册为动态库
# 链接的库名随 CANN 版本而异（op_def_registry / ge 相关），正式环境以 msOpGen 骨架为准
add_library(gcd123_tiling SHARED gcd123.cpp)

target_include_directories(gcd123_tiling PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${ASCEND_HOME_PATH}/include
)

# 参考链接项（按 CANN 版本调整）：
# target_link_libraries(gcd123_tiling
#     ${ASCEND_HOME_PATH}/lib64/libregister.so
#     ${ASCEND_HOME_PATH}/lib64/libgraph.so
# )
