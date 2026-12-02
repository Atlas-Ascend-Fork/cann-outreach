# atanh 算子（AscendC）

## 1. 算子功能

`atanh` 算子基于 AscendC 框架开发，对输入张量**逐元素计算反双曲正切**：

```
y = atanh(x) = 0.5 * ln((1 + x) / (1 - x))
```

- 算子名称：`atanh`
- 输入：1 个（`x`），要求每个元素位于 `(-1, 1)`
- 输出：1 个（`y`），与输入形状、数据类型完全一致
- Shape：4 维 `[N4, N3, N2, N1]`（默认测试 shape 为 `[4, 3, 2, 2]`）
- 数据类型：`float16`（Kernel 内部转换为 `float32` 计算以保证精度）
- 数据格式：`ND`

## 2. 适用环境

| 项目 | 要求 |
| --- | --- |
| 硬件 | 昇腾 AI 处理器（如 Ascend910B1 / Ascend310B1 系列的 Vector 核） |
| 软件 | CANN Toolkit（含 `ccec` 编译器、`atc`、`msopst` 等工具） |
| 操作系统 | Linux（aarch64 / x86_64 均可） |
| 依赖 | CMake >= 3.16、Python 3（测试脚本依赖 NumPy） |

## 3. 工程目录结构

```
atanh/
├── op_host/
│   ├── atanh.cpp          # Host 侧：Shape 推导、Tiling 策略、算子注册
│   └── atanh_tiling.h     # Tiling 数据结构定义（totalLen / tileDataNum / perCoreDataLen）
├── op_kernel/
│   └── atanh.cpp          # Kernel 侧：双缓冲流水实现，公式 0.5*ln((1+x)/(1-x))
├── scripts/
│   ├── gen_data.py        # 生成测试输入 x.bin 与参考输出 y_ref.bin
│   ├── verify_result.py   # 将算子输出 y.bin 与参考值对拍校验
│   └── run_test.sh        # 测试流程入口
├── build.sh               # 构建入口
├── CMakeLists.txt         # 构建配置（Host 动态库 + ccec 编译 Kernel）
└── README.md
```

## 4. 编译命令

在 Linux 环境下（已安装 CANN Toolkit）：

```bash
# 默认目标芯片 Ascend910B1
bash build.sh

# 指定目标芯片型号
bash build.sh Ascend310B1
```

构建产物位于 `build/` 目录：Host 侧动态库 `libatanh_host.so` 与 Kernel 目标文件 `atanh_kernel.o`。

## 5. 验证方法

1. **生成测试数据**：

   ```bash
   python3 scripts/gen_data.py
   ```

   生成 float16 输入 `x.bin`（取值 `(-0.9, 0.9)`，保证在定义域内）及 NumPy 参考输出 `y_ref.bin`。

2. **运行算子**：在具备目标硬件的环境下，通过 `msopst` 用例、AI Core 仿真或自建 ACL 推理用例调用 `atanh` 算子，将输出写入 `y.bin`。

3. **结果校验**：

   ```bash
   python3 scripts/verify_result.py y.bin y_ref.bin
   # 输出 [PASS] 即校验通过（默认容差 rtol=1e-2, atol=1e-2）
   ```

   或一键执行：

   ```bash
   bash scripts/run_test.sh
   ```

   第 2 步需在装有 CANN 且有昇腾硬件的环境完成；纯 x86 环境可跳过，仅用 `verify_result.py` 对拍已有输出文件。

## 6. 实现说明

- **Tiling 策略**：Host 侧按 `tileDataNum = 8192` 元素切分总量，均摊到多个 Vector 核（核数上限取自平台信息 `GetCoreNumAiv`），每个核处理 `perCoreDataLen`（`tileDataNum` 的整数倍），最后一个核覆盖剩余元素。
- **Kernel 流水**：采用双缓冲（`BUFFER_NUM = 2`）的 CopyIn → Compute → CopyOut 流水；计算时将 `float16` 提升为 `float32`，通过 `Add/Sub/Div/Ln/Muls` 五个矢量指令完成公式计算后取整写回，兼顾精度与性能。
