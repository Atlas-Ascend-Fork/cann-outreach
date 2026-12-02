# add_custom 算子工程

基于 Ascend C 编程语言实现的自定义算子 **add_custom**，对两个输入张量执行逐元素加法。

## 1. 算子功能

- 数学公式：`z = x + y`（逐元素加法）
- 输入：`x`、`y`，Shape 为二维 `[N2, N1]`（如 `[8, 4096]`），数据类型 `float16`，数据格式 `ND`
- 输出：`z`，与输入同 Shape、同类型，数据类型 `float16`，数据格式 `ND`
- 约束：`x`、`y` 的 Shape 与类型必须一致

## 2. 目录结构

```
add_custom/
├── op_host/                  # Host 侧实现
│   ├── add_custom.cpp        # 算子注册、InferShape、Tiling 计算
│   └── add_custom_tiling.h   # Tiling 数据结构定义
├── op_kernel/                # Kernel 侧实现（Ascend C）
│   └── add_custom.cpp        # 算子核函数实现
├── scripts/                  # 辅助与验证脚本
│   ├── gen_data.py           # 生成测试输入与期望结果
│   ├── verify_result.py      # 结果精度比对
│   └── run.sh                # 端到端验证脚本
├── build.sh                  # 构建入口
├── CMakeLists.txt            # 构建配置
└── README.md
```

## 3. 适用环境

| 项目 | 要求 |
| ---- | ---- |
| 硬件 | 昇腾 AI 处理器（Ascend 910 / 910B / 310P） |
| 操作系统 | Linux（Ubuntu 18.04/20.04、EulerOS 等） |
| 软件栈 | CANN Toolkit 6.3RC1 及以上版本 |
| 依赖 | Python 3.7+（numpy），CMake 3.16+，GCC |

## 4. 编译命令

在算子工程根目录（`add_custom/`）下执行：

```bash
# 仅编译（生成算子二进制包 build/out/...）
bash build.sh

# 编译并运行验证
bash build.sh --verify
```

也可手动指定 SoC 型号编译：

```bash
export SOC_VERSION=Ascend910B1   # 按实际芯片型号设置
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
```

> 编译前请确保已加载 CANN 环境：`source /usr/local/Ascend/ascend-toolkit/set_env.sh`

## 5. 验证方法

方式一：使用一体化脚本（编译 + 验证）：

```bash
bash build.sh --verify
```

方式二：分步执行：

```bash
# 1. 生成测试数据 x.bin / y.bin / z_golden.bin
python3 scripts/gen_data.py

# 2. 运行算子（通过编译产物或算子调用工具）
bash scripts/run.sh

# 3. 对比结果
python3 scripts/verify_result.py z_result.bin
```

验证通过的标准：输出 `z_result.bin` 与期望值 `z_golden.bin` 逐元素最大绝对误差小于 `1e-3`，脚本打印 `test pass`。

## 6. 实现说明

- **Host 侧**：注册算子输入输出（`x`/`y`/`z`），根据输入 Shape `[N2, N1]` 计算数据总量 `totalLength`，按每分块 65536 个元素计算 `tileNum`，通过 Tiling 数据结构下发到 Kernel 侧。
- **Kernel 侧**：采用双缓冲（`BUFFER_NUM = 2`）流水线：`CopyIn`（Global Memory → Unified Buffer）→ `Compute`（向量 `Add` 指令）→ `CopyOut`（Unified Buffer → Global Memory），按分块循环处理全部数据。
