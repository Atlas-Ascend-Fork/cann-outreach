#!/bin/bash
# 编译 add_custom 算子，产物输出到 build_out/
set -e

source /usr/local/Ascend/ascend-toolkit/set_env.sh   # 按实际安装路径修改

BUILD_DIR=./build
OUT_DIR=./build_out
rm -rf ${BUILD_DIR} ${OUT_DIR}
mkdir -p ${BUILD_DIR} ${OUT_DIR}

cd ${BUILD_DIR}
cmake .. -DCMAKE_BUILD_TYPE=Release \
         -DCMAKE_INSTALL_PREFIX=${OUT_DIR} \
         -DCANN_ROOT=/usr/local/Ascend/ascend-toolkit/latest
make -j8
make install
cd ..

echo "================================"
echo "Build success! Output: ${OUT_DIR}"
