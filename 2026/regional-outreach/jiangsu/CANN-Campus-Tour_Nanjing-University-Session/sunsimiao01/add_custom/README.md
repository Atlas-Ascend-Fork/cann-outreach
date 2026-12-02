# add_custom 算子

基于 Ascend C 实现的逐元素加法算子：`z = x + y`。

## 功能

- 输入：`x`、`y` 两个张量；输出：`z`。
- 数学公式：`z = x + y`（逐元素）。
- Shape：二维 `[N2, N1]`，例如 `[8, 2048]`。
- 数据类型：`float16`（half）。
- 数据格式：`ND`。
- 实现：每个 AI Core 处理一段连续数据，采用双缓冲（`BUFFER_NUM = 2`）的
  `CopyIn -> Compute -> CopyOut` 流水，向量 `Add` 完成加法。

## 目录结构

```
add_custom/
├── op_host/                 # Host 侧实现与 tiling
│   ├── add_custom.cpp       # 算子原型注册、shape/dtype 推导、tiling
│   └── add_custom_tiling.h  # Host/Kernel 共享的 tiling 结构体
├── op_kernel/               # Kernel 侧实现
│   └── add_custom.cpp       # Ascend C 核函数
├── scripts/                 # 辅助与验证脚本
│   ├── test_cpu.cpp         # CPU-debug 验证主程序（tikicpulib）
│   ├── run_test.sh          # 一键编译并运行 CPU 验证
│   ├── gen_data.py          # 生成 float16 输入/期望输出（上设备流程）
│   └── verify.py            # 比对输出与期望结果
├── build.sh                 # 构建入口
├── CMakeLists.txt           # 构建配置
└── README.md
```

## 适用环境

- CANN Toolkit 8.5.0（`ASCEND_HOME_PATH` 指向安装目录）。
- 目标 SOC：`Ascend910B1`（`ascend910b`）。
- 验证方式：
  - **CPU-debug（默认，无需 NPU）**：通过 `tikicpulib` 在 CPU 上模拟 AI Core 运行核函数。
  - **上设备（NPU）**：`op_host/` 经 AscendC 算子构建框架（msopgen / opbuild）编译为自定义算子包后，用 `gen_data.py` / `verify.py` 做数据级验证。

## 编译命令

先加载 CANN 环境，再构建：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh   # 使 ASCEND_HOME_PATH 生效
bash build.sh                                        # 配置并编译，产物 build/add_custom_test
```

`build.sh` 默认以 `SOC_VERSION=Ascend910B1` 走 CPU-debug 目标，可通过环境变量覆盖：

```bash
SOC_VERSION=Ascend910B1 bash build.sh
```

## 验证方法

### CPU-debug（推荐，无 NPU 即可运行）

```bash
bash scripts/run_test.sh
```

脚本会编译并运行 `scripts/test_cpu.cpp`：在 `[8, 2048]` 的 float16 数据上启动核函数，
逐元素校验 `z == x + y`，全部通过时输出：

```
PASS: add_custom CPU test, 16384 elements verified
```

### 上设备数据级验证

```bash
python3 scripts/gen_data.py --shape 8 2048 --out ./data   # 生成 x.bin / y.bin / z_expected.bin
# 在设备上运行算子得到 z.bin 后：
python3 scripts/verify.py --shape 8 2048 --expected ./data/z_expected.bin --actual ./data/z.bin
```

## Tiling 说明

- `totalLength = N2 * N1`，按 `BLOCK_DIM = 8` 个核均分，每核 `blockLength = totalLength / 8`。
- 每核再切分为 `tileNum` 组双缓冲 tile，`tileLength = blockLength / tileNum / BUFFER_NUM`。
- 为保证每个 tile 满且 256 B 对齐，`blockLength` 应为 `BUFFER_NUM * 128 = 256` 的整数倍；
  示例 shape `[8, 2048]`（`totalLength = 16384`，`blockLength = 2048`，`tileNum = 8`，`tileLength = 128`）满足该约束。