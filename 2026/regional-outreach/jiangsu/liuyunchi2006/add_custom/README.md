# add_custom 算子

基于 Ascend C 实现的逐元素加法算子：`z = x + y`。

## 算子规格

| 项目 | 说明 |
| ---- | ---- |
| 算子名称 | add_custom |
| 数学公式 | z = x + y |
| Shape | 2 维 [N2, N1]（x、y 同形） |
| 数据类型 | float16 (fp16) |
| 数据格式 | ND |

## 目录结构

```
add_custom/
├── add_custom.ini          # 算子信息描述
├── CMakeLists.txt          # CPU 调试构建脚本
├── op_host/
│   ├── add_custom.cpp      # 算子注册、shape 推导、tiling
│   └── add_custom_tiling.h # host/device 共享的 tiling 结构
├── op_kernel/
│   ├── add_custom.cpp      # Ascend C kernel 实现
│   └── main.cpp            # CPU Debug 入口
└── scripts/
    └── gen_data.py         # 测试数据生成
```

## 实现要点

- **kernel 侧**（`op_kernel/add_custom.cpp`）：
  - `KernelAddCustom` 类采用 `CopyIn -> Compute -> CopyOut` 三阶段流水；
  - `TILE_LENGTH = 4096`，双缓冲（`BUFFER_NUM = 2`）隐藏搬运时延；
  - 核心计算调用矢量算子 `Add(zLocal, xLocal, yLocal, TILE_LENGTH)`。
- **host 侧**（`op_host/add_custom.cpp`）：
  - 注册输入 `x`、`y`，输出 `z`，均限定 `DT_FLOAT16` + `FORMAT_ND`；
  - `InferShape` 将输出 shape 设为与输入 x 一致；
  - tiling 计算总元素数 `totalLength = N2 * N1` 并下发。

## 构建与运行（CPU Debug）

```bash
# 1. 配置 CANN 环境
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh

# 2. 生成测试数据（形状 [4, 4096]，fp16）
python3 scripts/gen_data.py

# 3. 编译运行
mkdir -p build && cd build
cmake .. && make
./add_custom

# 4. 比对结果（期望 z = 3.0）
python3 -c "import numpy as np; print(np.fromfile('../output/output_z.bin', dtype=np.float16).reshape(4, 4096)[0, :5])"
```

## NPU 上运行

将本目录作为自定义算子工程，通过 CANN 的 `build.sh` / `custom_op` 部署流程编译为 `libadd_custom.so` 并安装算子库后，即可在 ACL/ATC 调用（在 `CMakeLists.txt` 中替换 `ASCENDC_CPU_DEBUG` 编译选项为 NPU 模式）。
