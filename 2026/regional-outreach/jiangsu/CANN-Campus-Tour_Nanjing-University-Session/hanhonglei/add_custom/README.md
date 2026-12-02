# add_custom 算子

基于 **Ascend C** 编程语言实现的自定义算子工程，对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`。

## 算子功能

- **数学公式**：`z = x + y`
- **输入**：`x`、`y`，均为 2 维张量，shape 形如 `[N1, N2]`
- **输出**：`z`，shape 与输入一致
- **数据类型**：`float16`（half）
- **数据格式**：`ND`

## 适用环境

| 项目 | 要求 |
| ---- | ---- |
| 硬件 | 昇腾 AI 处理器（Ascend 910 / 910B / 310P 等支持 Ascend C 的型号） |
| 软件 | CANN Toolkit（建议 8.0 及以上版本，含 Ascend C 编译工具链） |
| 操作系统 | Linux（aarch64 或 x86_64） |
| 依赖 | Python 3.x + NumPy（仅测试脚本需要） |

使用前请先安装 CANN Toolkit 并设置环境变量：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

## 目录结构

```
add_custom/
├── op_host/                     # Host 侧实现
│   ├── add_custom.cpp           # 算子注册、InferShape、InferDataType、Tiling
│   └── add_custom_tiling.h      # Host/Kernel 共享的 Tiling 数据结构
├── op_kernel/                   # Kernel 侧实现 (Ascend C)
│   └── add_custom.cpp           # KernelAddCustom: CopyIn -> Compute -> CopyOut
├── scripts/                     # 辅助脚本与测试脚本
│   ├── gen_build_and_install.sh # 构建并打包安装自定义算子
│   ├── gen_data.py              # 生成输入数据 x.bin / y.bin
│   ├── run_add_custom_test.py   # ACL 端到端调用测试
│   └── verify_result.py         # 结果正确性校验
├── build.sh                     # 构建入口
├── CMakeLists.txt               # 构建配置
└── README.md
```

## 编译命令

```bash
# 指定目标型号编译并打包（产物输出到 build_out/）
./build.sh Ascend910B1

# 其他型号示例
./build.sh Ascend910
./build.sh Ascend310P3
```

编译完成后，自定义算子包 `custom_opp_*.run` 生成于 `build_out/venti/` 目录，脚本会自动执行安装；也可手动执行：

```bash
bash build_out/venti/custom_opp_*.run
```

## 验证方法

编译并安装算子包后，在任意工作目录执行以下步骤（脚本位于 `scripts/`）：

1. **生成输入数据**

   ```bash
   python3 scripts/gen_data.py 8 8
   ```

   在当前目录生成 `x.bin`、`y.bin`（shape 为 `[8, 8]` 的 float16 数据）。

2. **运行端到端测试**（需要昇腾硬件环境，已 `source set_env.sh` 且安装算子包）

   ```bash
   python3 scripts/run_add_custom_test.py
   ```

   脚本通过 ACL 接口调用 `AddCustom` 算子，并用 NumPy 计算理论值 `z = x + y` 进行对比。

3. **校验结果文件**

   若已通过其他方式得到算子输出 `z.bin`，可单独校验：

   ```bash
   python3 scripts/verify_result.py 8 8
   ```

   读取当前目录的 `x.bin`、`y.bin`、`z.bin`，最大误差小于 0.01 时输出 `test pass`。

## 实现说明

- **Host 侧**：`TilingFunc` 根据输入元素总数计算核数与分块数，通过 `TilingData` 下发给 Kernel；`InferShape`/`InferDataType` 保证输出 `z` 与输入 `x` 的 shape、dtype 一致。
- **Kernel 侧**：`KernelAddCustom` 采用标准 **CopyIn → Compute → CopyOut** 流水线，双缓冲（`BUFFER_NUM = 2`）提升搬运与计算的重叠度；每个核处理 `totalLength / blockNum` 个元素，内部再按 `TILE_LENGTH` 分块循环。
