# add_custom 算子工程

## 1. 算子功能

`add_custom` 是基于 Ascend C 编程语言实现的逐元素加法算子：

- 数学公式：`z = x + y`（逐元素相加）
- 输入：两个张量 `x`、`y`，Shape 为 2 维 `[N2, N1]`，数据类型 `float16`，数据格式 `ND`
- 输出：张量 `z`，与输入同 Shape、同类型、同格式
- 实现说明：
  - Host 侧完成 shape 推导、tiling 切分（按 AI Core 数做核间分配，每核内再分 8 片循环处理）；
  - Kernel 侧采用双缓冲（`BUFFER_NUM = 2`）的 CopyIn → Compute（`Add` 指令）→ CopyOut 流水结构。

## 2. 目录结构

```
add_custom/
├── op_host/                 # Host侧实现
│   ├── add_custom.cpp       # 算子注册、shape推导、tiling实现
│   └── add_custom_tiling.h  # tiling数据结构定义
├── op_kernel/               # Kernel侧实现
│   └── add_custom.cpp       # Ascend C kernel实现
├── scripts/                 # 辅助脚本与验证脚本
│   ├── gen_data.py          # 生成测试输入与期望输出
│   ├── verify_result.py     # 结果精度校验
│   └── run_add_custom.sh    # 一键构建+验证脚本
├── build.sh                 # 构建入口
├── CMakeLists.txt           # 构建配置
└── README.md
```

## 3. 适用环境

| 项目 | 要求 |
| --- | --- |
| 硬件 | 昇腾 AI 处理器（Atlas A2 训练系列产品 / Atlas 推理系列产品，默认适配 `ascend910b`、`ascend310p`） |
| CANN 软件包 | 8.0.RC1 及以上版本（含 Ascend C 编译器与 ops.cmake） |
| 操作系统 | Ubuntu 18.04/20.04、EulerOS 2.8+ 等已安装驱动固件的 Linux |
| 依赖 | CMake ≥ 3.5.1、GCC ≥ 7.3、python3、numpy（脚本使用） |

## 4. 编译方法

在工程根目录执行：

```bash
bash build.sh                # 默认 ascend910b
bash build.sh ascend310p     # 指定其他芯片型号
```

CANN 软件包安装路径非默认（`/usr/local/Ascend/ascend-toolkit/latest`）时：

```bash
export ASCEND_CANN_PACKAGE_PATH=/path/to/ascend-toolkit/latest
bash build.sh
```

编译产物位于 `build_out/` 下的算子安装包 `add_custom_<soc_version>.run`。

## 5. 验证方法

### 5.1 安装算子包

```bash
bash build_out/add_custom_<soc_version>.run
```

### 5.2 一键验证（推荐）

```bash
bash scripts/run_add_custom.sh [SOC_VERSION] [N2] [N1]
```

脚本依次完成：生成测试数据（`gen_data.py`，float16 的 `x`、`y` 与期望输出 `expected_z.bin`）→ 编译打包 → 安装 → 运行 → 结果校验（`verify_result.py`）。

若已有宿主侧调用程序（如 CANN 样例 `AclNNInvocation`，读取 `scripts/result/input_x.bin`、`input_y.bin`，输出 `output_z.bin`），可一并接入：

```bash
RUN_CMD="./AclNNInvocation" bash scripts/run_add_custom.sh
```

### 5.3 分步验证

```bash
# 1. 生成数据：shape=[8, 256]，float16
python3 scripts/gen_data.py 8 256 ./result

# 2. 由宿主侧调用程序执行算子，生成 ./result/output_z.bin
#    （参考CANN官方样例 AclNNInvocation / AclNNInvocationNaive）

# 3. 校验实际输出与期望输出
python3 scripts/verify_result.py ./result/output_z.bin ./result/expected_z.bin
```

校验通过时输出 `[PASS] all elements match ...`；容差默认 `rtol=1e-2`（float16 精度），可通过第三个参数调整。

## 6. 接口说明

| 参数 | 说明 |
| --- | --- |
| x（输入） | `float16`，`ND`，Shape `[N2, N1]` |
| y（输入） | `float16`，`ND`，Shape `[N2, N1]`，与 x 相同 |
| z（输出） | `float16`，`ND`，Shape `[N2, N1]`，z = x + y |
