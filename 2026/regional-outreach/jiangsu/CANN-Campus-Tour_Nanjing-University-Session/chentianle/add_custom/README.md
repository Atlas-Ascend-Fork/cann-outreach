# add_custom 算子工程

基于 **Ascend C** 编程语言实现的自定义逐元素加法算子 `add_custom`。

## 1. 算子功能

对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`，数学公式：

```
z = x + y
```

| 属性 | 说明 |
| ---- | ---- |
| 算子名称 | add_custom |
| 输入 | x、y（float16，ND） |
| 输出 | z（float16，ND） |
| Shape | 二维 `[N2, N1]`（x、y、z 三者 shape 相同） |
| 数据类型 | float16（half） |
| 数据格式 | ND |
| 实现方式 | AICore 单核 + 双缓冲（Double Buffer）流水，CopyIn → Compute → CopyOut |

## 2. 适用环境

- 硬件：Atlas 系列推理/训练产品（默认 SoC 型号 `Ascend910B1`，可通过 `-v` / `SOC_VERSION` 修改为 `Ascend310P3` 等）
- 操作系统：Linux（x86_64 / aarch64）
- 软件：CANN Toolkit（建议 8.0 及以上版本），已安装 GCC、CMake 3.16+、Python 3（用于验证脚本，需 numpy）

## 3. 目录结构

```
add_custom
├── op_host/                 # Host 侧：算子原型注册、shape 推导、tiling
│   ├── add_custom.cpp
│   └── add_custom_tiling.h
├── op_kernel/               # Device 侧：Ascend C kernel 实现
│   └── add_custom.cpp
├── scripts/                 # 辅助与验证脚本
│   ├── gen_data.py          # 生成输入数据与 golden 结果
│   ├── verify_result.py     # 输出与 golden 逐元素比对
│   └── run_verify.sh        # 数据生成 / 结果验证封装
├── build.sh                 # 构建入口
├── CMakeLists.txt           # 构建配置
└── README.md
```

## 4. 编译命令

```bash
# 默认环境（Ascend910B1，CANN 安装于 /usr/local/Ascend/ascend-toolkit/latest）
./build.sh

# 指定 AI 处理器型号
./build.sh -v Ascend310P3

# 指定 CANN 安装路径
./build.sh -c /home/user/Ascend/ascend-toolkit/latest

# 也可通过环境变量
SOC_VERSION=Ascend910B1 ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest ./build.sh
```

编译产物输出到 `output/` 目录（kernel 二进制与 Host 侧算子库）。

## 5. 验证方法

1. **生成测试数据**（输入 x、y 与 golden 结果 z = x + y，shape 以 `[8, 2048]` 为例）：

   ```bash
   ./scripts/run_verify.sh gen --shape 8 2048 --dir ./data
   ```

2. **执行算子**：通过 AclNN 调用工程或算子执行工具加载 `output/` 下的编译产物，输入 `data/input_x.bin`、`data/input_y.bin`，将输出保存为 `output/z.bin`。

3. **比对验证**：

   ```bash
   ./scripts/run_verify.sh check --output ./output/z.bin --golden ./data/golden.bin
   ```

   输出 `[PASS]` 即验证通过；也可直接调用底层脚本：

   ```bash
   python3 scripts/verify_result.py --output ./output/z.bin --golden ./data/golden.bin
   ```

## 6. 约束说明

- 当前 Tiling 策略为单核顺序处理，`TILE_LENGTH = 2048`（float16 元素），要求张量元素总数 `N2 × N1` 能被 `2048` 整除（例如 `[8, 2048]`、`[4, 4096]`）。若需支持任意 shape，可扩展 Tiling 增加尾块处理逻辑。
- kernel 中 `Process()` 已按 Tiling 下发的 `totalLength`、`tileLength` 分片处理，双缓冲队列深度为 2。
