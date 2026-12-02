#!/bin/bash
# add_custom 算子构建运行脚本（CPU Debug 模式）
# 用法: bash build.sh
set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
BUILD_DIR=${SCRIPT_DIR}/build

# 1. 配置 CANN 环境（按实际安装路径调整）
if [ -f /usr/local/Ascend/ascend-toolkit/latest/set_env.sh ]; then
    source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
else
    echo "[WARN] 未找到 set_env.sh，请确认 CANN toolkit 安装路径"
fi

# 2. 生成测试数据
python3 ${SCRIPT_DIR}/scripts/gen_data.py

# 3. 编译
mkdir -p ${BUILD_DIR}
cd ${BUILD_DIR}
cmake ..
make -j$(nproc)

# 4. 运行
./add_custom

# 5. 结果校验（期望值 3.0）
python3 -c "
import numpy as np
z = np.fromfile('${SCRIPT_DIR}/output/output_z.bin', dtype=np.float16).reshape(4, 4096)
assert np.all(z == np.float16(3.0)), '结果比对失败'
print('校验通过: z = x + y = 3.0')
"
