# add_custom 算子构建脚本（基于昇腾 CANN 自定义算子工程）
# 用法（在安装 CANN 环境后，bash 环境执行）:
#   bash build.sh
# 或直接使用 CMake（需先 source CANN 的 set_env.bash）:
#   mkdir -p build && cd build && cmake .. && make

ASCEND_HOME=${ASCEND_HOME:-/usr/local/Ascend}
export PATH=${ASCEND_HOME}/latest/compiler/ccec/bin:${PATH}

set -e

# 1. 编译 device 侧 kernel（NPU 模式）
ccec -O2 -march=ascend910b4 --diag_warning=elf_entity_redefined_initializers \
     -I${ASCEND_HOME}/latest/include \
     add_custom.cpp -o add_custom.o -c

# 2. 编译 host 侧主程序
aarch64-linux-gnu-g++ -O2 \
    -I${ASCEND_HOME}/latest/include \
    -I${ASCEND_HOME}/latest/runtime/include \
    main.cpp -o main -L${ASCEND_HOME}/latest/runtime/lib64 -lascendcl

echo "build done."
