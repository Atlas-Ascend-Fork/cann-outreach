# add_custom 算子

基于 Ascend C 编程语言实现的逐元素加法算子，对两个输入张量执行 `z = x + y`。

- **算子名称**：`add_custom`
- **数学公式**：`z = x + y`（逐元素相加）
- **Shape**：二维 `[N2, N1]`
- **数据类型**：`float16`（half）
- **数据格式**：ND

## 目录结构

```
add_custom/
├── op_host/
│   ├── add_custom.cpp         # Host 侧实现：Tiling、Shape/类型推导、算子注册
│   └── add_custom_tiling.h    # Tiling 数据结构定义
├── op_kernel/
│   └── add_custom.cpp         # Kernel 侧实现：多核切分 + 双缓冲流水
├── scripts/
│   ├── gen_data.py            # 生成测试数据 x.bin / y.bin / golden.bin
│   └── verify_result.py       # 对比算子输出与期望结果
├── build.sh                   # 构建入口脚本
├── CMakeLists.txt             # CMake 构建配置
└── README.md
```

## 适用环境

| 项目 | 要求 |
|------|------|
| 硬件 | 昇腾 AI 处理器（Atlas A2 / Ascend 910B 系列） |
| CANN 版本 | CANN Toolkit 8.0 及以上 |
| 操作系统 | Linux（需已安装 CANN Toolkit） |
| 依赖 | CMake >= 3.16、Python 3（numpy，用于脚本验证） |

## 编译方法

在安装了 CANN Toolkit 的 Linux 环境下执行：

```bash
# 1. source CANN 环境变量（按实际安装路径调整）
source /usr/local/Ascend/ascend-toolkit/setenv.sh

# 2. 编译算子
bash build.sh
```

或直接使用 CMake：

```bash
mkdir -p build && cd build
cmake .. && make -j
```

可通过环境变量 `ASCEND_HOME_PATH` 指定 CANN 安装路径。

## 验证方法

按以下步骤在真实环境（或模拟器）中运行并验证：

```bash
# 1. 生成测试数据（默认 Shape 为 [8, 2048]，可通过参数指定其他二维 Shape）
python3 scripts/gen_data.py          # 生成 x.bin / y.bin / golden.bin

# 2. 运行算子（使用 CANN 工具链的 acl 模拟器或真机调用算子）
#    将算子输出保存为 scripts/result.bin

# 3. 对比结果（逐元素误差 <= 1e-3 视为通过）
python3 scripts/verify_result.py
```

验证通过时输出：

```
[PASS] max diff = x.xxxxxx e-xx <= 0.001
       add_custom 算子验证通过
```

## 实现说明

- **Kernel 侧**（`op_kernel/add_custom.cpp`）：采用多核并行 + 单核内多次循环切分的经典模式。每个核处理 `totalLength / 核数` 个元素，内部再按 `tileNum` 次循环搬运；使用 `TPipe` 双缓冲（`BUFFER_NUM = 2`）让数据搬运与计算流水并行。
- **Host 侧**（`op_host/add_custom.cpp`）：`TilingFunc` 完成核数与数据切分参数计算并下发；`InferShape` 将输出 Shape 设为与输入相同；算子通过 `OP_ADD` 注册到算子库，目标芯片配置为 `ascend910b`。
