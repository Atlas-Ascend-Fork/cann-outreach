# gcd123 最大公约数算子

基于 **AscendC 框架**开发的自定义算子，用于求两个张量按维度 Broadcast 后逐元素的最大公约数（GCD）。

## 1. 算子功能

- **算子名称**：`gcd123`
- **输入**：
  - `self`：float16，ND 格式，4 维 `[N4, N3, N2, N1]`
  - `other`：float16，ND 格式，4 维 `[N4, N3, N2, N1]`
- **输出**：
  - `out`：float16，ND 格式，Shape 为 `self` 与 `other` 逐维 **Broadcast** 后的 Shape
- **计算语义**：float16 数据承载整数值（如 12.0、45.0），算子内部取整后用欧几里得算法求最大公约数，结果仍以 float16 写出。例如 `gcd(12.0, 8.0) = 4.0`。
- **Broadcast 规则**：逐维比较，两维相等或其中一维为 1 即满足；输出该维取较大值。

## 2. 适用环境

| 项目 | 要求 |
| --- | --- |
| 硬件 | 昇腾 AI 处理器（Atlas A2 系列，`ascend910b`） |
| 框架 | CANN Toolkit（含 AscendC 算子开发框架，需包含 `tools/cmake`） |
| 操作系统 | Linux（aarch64 / x86_64 均可） |
| 依赖 | CMake ≥ 3.16、GCC（C++17）、Python 3（用于脚本验证） |

## 3. 工程结构

```
gcd123/
├── op_host/            # Host 侧：算子注册、Shape 推导、Tiling
│   ├── gcd123.cpp          # 算子定义 + InferShape + Tiling 实现
│   └── gcd123_tiling.h     # TilingData 定义（Host/Kernel 共用）
├── op_kernel/          # Kernel 侧：AI Core 上执行的实现
│   └── gcd123.cpp          # Broadcast 索引映射 + 欧几里得 GCD
├── scripts/            # 辅助与测试脚本
│   ├── gen_data.py         # 生成输入数据与期望输出
│   ├── verify_result.py    # 输出与期望逐元素比对
│   └── run_test.sh         # 一键执行数据生成与验证流程
├── build.sh            # 构建入口
├── CMakeLists.txt      # 构建配置
└── README.md           # 本文件
```

## 4. 编译命令

在装有 CANN Toolkit 的昇腾环境中执行：

```bash
# 1. 加载 CANN 环境（按实际安装路径调整）
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 2. 编译（产物输出到 build/ 目录）
bash build.sh
```

如 CANN 未安装在默认路径，可显式指定：

```bash
export ASCEND_HOME_PATH=/path/to/ascend-toolkit/latest
bash build.sh
```

编译完成后 `build/` 目录下会生成：

- `libgcd123_host.so`：Host 侧算子库（算子注册、Shape 推导、Tiling）
- `libgcd123_kernel.so`：Kernel 侧算子库（AI Core 上执行）

## 5. 验证方法

### 5.1 生成测试数据

```bash
cd scripts
bash run_test.sh
```

会在 `scripts/data/` 下生成：

- `self.bin` / `other.bin`：float16 输入数据（默认 Shape 分别为 `[2,1,4,1]` 和 `[1,2,1,4]`，可用 `gen_data.py --self-shape N4 N3 N2 N1 --other-shape ...` 自定义）
- `expected.bin`：Broadcast 后逐元素 GCD 的期望输出

### 5.2 算子上卡执行并校验

在 CANN 执行链路（如单算子调用程序、acl 推理程序或框架插件）中加载算子库，将 `self.bin` / `other.bin` 作为输入执行 `gcd123`，把输出保存为 `out.bin`，然后与期望值比对：

```bash
python3 scripts/verify_result.py --out out.bin --expected scripts/data/expected.bin
```

输出 `[PASS]` 即表示全部元素与期望一致（允许 1e-3 误差）；不一致时返回非零退出码并列出不匹配元素数。

### 5.3 结果示例

以默认 Shape 为例：`self=[2,1,4,1]`、`other=[1,2,1,4]` Broadcast 后输出 Shape 为 `[2,2,4,4]`，输出每个元素等于对应位置两输入的整数最大公约数。
