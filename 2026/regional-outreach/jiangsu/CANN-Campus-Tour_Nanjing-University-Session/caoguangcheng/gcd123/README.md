# gcd123 算子工程

基于 **AscendC（CANN）** 框架开发的自定义算子 `gcd123`，用于按元素计算两个张量的**最大公约数（Greatest Common Divisor, GCD）**。

## 1. 算子功能

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `gcd123` |
| 功能 | 按元素求最大公约数：`out[i] = gcd(self[i], other[i])`（欧几里得辗转相除法） |
| 输入 | `self`（float16，ND，4 维 `[N4, N3, N2, N1]`）、`other`（float16，ND，4 维，与 self 满足 Broadcast 关系） |
| 输出 | `out`（float16，ND），Shape 为 `self` 与 `other` Broadcast 后的 Shape |
| 数据类型 | float16（张量中保存的均为非负整数） |
| 数据格式 | ND |
| Shape 形状 | 4 维，如 `[N4, N3, N2, N1]`；`other` 各维可为 1（广播），`out` 形状为二者逐维 Broadcast 的结果 |

**示例**：`self` 形状 `[4, 2, 3, 8]`，`other` 形状 `[4, 2, 3, 1]`，则 `out` 形状为 `[4, 2, 3, 8]`，`out[n4][n3][n2][j] = gcd(self[...][j], other[...][0])`。

## 2. 目录结构

```
gcd123/
├── op_host/                 # Host 侧
│   ├── gcd123.cpp           # 算子注册：Shape 推导、数据类型推导、Tiling
│   └── gcd123_tiling.h      # Tiling 数据结构定义
├── op_kernel/               # Kernel 侧
│   └── gcd123.cpp           # AI Vector Core 实现（按行搬入 + 辗转相除 + 搬出）
├── scripts/                 # 辅助与验证脚本
│   ├── gen_data.py          # 生成测试输入与期望输出（float16 二进制）
│   └── verify_result.py     # 比对算子实际输出与期望输出
├── build.sh                 # 构建入口
├── CMakeLists.txt           # 构建配置（Host 编译 + ccec 交叉编译 Kernel）
└── README.md
```

## 3. 适用环境

- 操作系统：Linux（x86_64 / aarch64）
- CANN 软件包：ascend-toolkit 8.0.RC1 及以上版本（含 `ccec` 编译器、AscendC 头文件）
- 硬件：Atlas A2 / Ascend 910B 系列（默认 `SOC_VERSION=Ascend910B4`，可通过环境变量更换）
- Python 3.7+（仅验证脚本需要，需安装 numpy）

## 4. 编译方法

```bash
# 配置 CANN 环境变量（按实际安装路径调整）
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh

# 在工程根目录执行构建
bash build.sh

# 指定 SoC 型号
SOC_VERSION=Ascend910B4 bash build.sh
```

编译产物输出到 `build/dist/`：

- `libgcd123_host.so` — Host 侧算子库（Shape 推导 + Tiling）
- `gcd123.o` — Kernel 侧 AI Core 目标码

> 说明：`build/` 为编译生成目录，不包含在交付清单中。

## 5. 验证方法

按以下步骤在目标环境（部署 CANN 且可访问 Ascend 设备）上验证：

1. **生成测试数据**（在 `scripts/` 下产生 `input_self.bin`、`input_other.bin`、`expect_out.bin`）：

   ```bash
   cd gcd123/scripts
   python3 gen_data.py            # 默认 Shape [4, 2, 3, 8]，self/other 均不广播
   python3 gen_data.py 4 2 3 8 1 8   # other 最后一维广播（形状 [4,2,3,1]）
   ```

2. **运行算子**：将 `input_self.bin`、`input_other.bin` 作为 `self`、`other` 输入，
   通过 aclnn 执行（或接入算子工程自定义调用脚本）调用 `gcd123`，将输出保存为 `out.bin`。

3. **比对结果**：

   ```bash
   python3 verify_result.py out.bin
   # 输出 [verify] PASS: all N elements match. 即验证通过
   ```

## 6. 实现说明

- **Host 侧**：`InferShape` 对两输入做逐维 Broadcast 得到输出 Shape；`Tiling` 将输出按“行”（最后一维 `N1` 个元素）划分到各 AI Vector Core，并下发输出 Shape、输入 Shape 及行偏移步长（广播维度步长为 0）。
- **Kernel 侧**：每个核逐行处理——用 `DataCopyPad` 搬入 `self` 行与 `other` 行（某输入最后一维为 1 时只搬 1 个元素，行内其余位置复用该元素实现广播）；对每个元素将 float16 取整为 int32 后用辗转相除法求 GCD，结果写回 float16 并搬出。
- **约束**：输入张量中保存的应为非负整数（float16 可精确表示范围内，如 < 30000）。
