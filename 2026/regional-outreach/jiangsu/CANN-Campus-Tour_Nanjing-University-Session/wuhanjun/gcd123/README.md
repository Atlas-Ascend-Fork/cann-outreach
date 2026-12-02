# gcd123 算子（AscendC 自定义算子）

## 1. 算子功能

`gcd123` 用于求**最大公约数（Greatest Common Divisor, GCD）**。

- 算子名称：`gcd123`
- 输入参数：`self`、`other`（2 个输入）
- 输出参数：`out`（1 个输出）
- Shape：4 维，形如 `[N4, N3, N2, N1]`
- Broadcast 关系：`self` 与 `other` 的 Shape 需满足 Broadcast 关系（逐维相等或有一方为 1）
- 输出 Shape：`out` 的 Shape 等于 `self` 与 `other` Broadcast 后的 Shape
- 数据类型：`float16`（按整数值语义参与欧几里得 GCD 计算）
- 数据格式：`ND`
- 计算逻辑：对 broadcast 后的每一对元素 `(a, b)`，执行欧几里得算法求最大公约数，逐元素写入 `out`

## 2. 适用环境

- 硬件：Atlas A2 / Atlas 800I A2 等搭载 Ascend AI Core 的昇腾设备（`__aicore__` Kernel）
- 软件栈：CANN Toolkit（含 AscendC 开发框架），Linux 环境（如 Ubuntu 18.04+）
- 依赖：CMake >= 3.16、GCC（C++14）、Python 3 + NumPy（仅验证脚本需要）

## 3. 工程目录

```
gcd123/
├── op_host/                # Host 侧实现
│   ├── gcd123.cpp          # Shape 推导、dtype 推导、Tiling 实现、算子注册
│   └── gcd123_tiling.h     # TilingData 结构定义（Host/Kernel 共用）
├── op_kernel/              # Kernel 侧实现
│   └── gcd123.cpp          # AiCore Kernel：broadcast 索引 + 逐元素 GCD
├── scripts/                # 辅助与验证脚本
│   ├── gen_data.py         # 生成输入数据与期望结果
│   ├── run_verify.sh       # 端到端验证辅助入口
│   └── verify_result.py    # 输出 vs 期望结果校验
├── build.sh                # 构建入口
├── CMakeLists.txt          # 构建配置
└── README.md               # 本文件
```

## 4. 编译命令

先加载 CANN 环境变量（按实际安装路径调整）：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

执行构建：

```bash
bash build.sh            # 默认 ASCEND 模式
# 或: bash build.sh CPU
```

构建产物输出至 `build_out/`（Host 侧 `libcust_op_master.so` 与 Kernel 侧 `cust_ai_kernels` 等）。

## 5. 验证方法

1. **生成测试数据与期望结果**：

```bash
bash scripts/run_verify.sh 4,3,2,2 4,1,2,1
```

脚本会生成 `scripts/data/` 下的 `input_self.npy`、`input_other.npy`、`expect_out.npy`（两组 Shape 逐维满足 Broadcast 关系）。

2. **执行算子**：通过 acl 单算子调用 / msOpST 等方式加载编译产物，将 `input_self.npy`、`input_other.npy` 送入 `gcd123` 算子，得到实际输出 `out.npy`。

3. **校验结果**：

```bash
python3 scripts/verify_result.py <out.npy>          # 默认对比 scripts/data/expect_out.npy
```

输出 `[PASS]` 表示结果与期望一致；Shape 不一致或数值不一致会输出 `[FAIL]` 及差异信息。

## 6. 约束说明

- 输入必须为 4 维 `[N4, N3, N2, N1]`，且 `self`、`other` 满足逐维 Broadcast 关系，否则 Shape 推导失败。
- 输入 `float16` 数据应取可精确表示的非负整数值（0 ~ 2048 范围内安全），GCD 按整数语义计算；负数取绝对值后计算。
