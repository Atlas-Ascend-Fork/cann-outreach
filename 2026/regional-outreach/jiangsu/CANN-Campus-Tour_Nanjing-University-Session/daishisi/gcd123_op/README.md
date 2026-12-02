# gcd123 算子说明

## 1. 算子功能

`gcd123` 是基于 AscendC（昇腾 CANN）框架开发的自定义算子，用于计算两个张量的**逐元素最大公约数（Greatest Common Divisor, GCD）**。

- 算子名称：`gcd123`
- 输入：`self`、`other`（2 个输入）
- 输出：`out`（1 个输出）
- 计算规则：`out[i] = gcd(self[i], other[i])`，两输入按 Broadcast 规则逐元素对齐后求最大公约数（按整数语义计算，fp16 中存储的数值视为整数）
- Shape：固定 4 维 `[N4, N3, N2, N1]`
- Broadcast 要求：`self` 与 `other` 的 Shape 须满足 Broadcast 关系（对应维度相等或其一为 1）；输出 `out` 的 Shape 等于二者 Broadcast 后的 Shape
- 数据类型：`float16`
- 数据格式：`ND`

示例：

```
self  shape = [2, 1, 4, 1]      self = [[[[8]],[[6]],[[4]],[[2]]] ...]
other shape = [2, 3, 1, 2]      other = [[[[12, 18]]] ...]
out   shape = [2, 3, 4, 2]      out[i] = gcd(broadcast 后的对应元素)
```

## 2. 适用环境

| 项目 | 要求 |
| ---- | ---- |
| 硬件 | 昇腾 AI 处理器（Atlas 系列，支持 AscendC 的 AI Core） |
| 操作系统 | Linux（aarch64 / x86_64） |
| 软件栈 | CANN Toolkit（ascend-toolkit，含 AscendC 算子开发框架） |
| 编译工具 | CMake >= 3.16、GNU C/C++（c++14）、bash |

环境准备：安装 CANN Toolkit 后执行

```bash
source /usr/local/Ascend/ascend-toolkit/latest/setenv.bash
```

或导出环境变量：

```bash
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
```

## 3. 工程目录结构

```
gcd123_op/
├── op_host/                  # Host 侧实现
│   ├── gcd123.cpp            # 算子注册、形状推理（InferShape）、tiling 实现
│   └── gcd123_tiling.h       # tiling 数据结构定义（Host/Kernel 共用）
├── op_kernel/                # Kernel 侧实现
│   └── gcd123.cpp            # AI Core 核函数：广播寻址 + 欧几里得算法求 GCD
├── scripts/                  # 辅助脚本与验证脚本
│   ├── check_project.py      # 工程完整性与结构检查
│   └── test_broadcast.py     # Broadcast shape/步长逻辑验证（CPU 侧）
├── build.sh                  # 构建入口
├── CMakeLists.txt            # 构建配置
└── README.md                 # 本文件
```

## 4. 编译命令

在工程根目录执行：

```bash
bash build.sh
```

或指定输出目录：

```bash
bash build.sh /path/to/build_output
```

`build.sh` 会自动定位 CANN Toolkit、加载环境变量，并通过 CMake 完成 Host 侧编译与 Kernel 侧源码组织。

## 5. 验证方法

### 5.1 工程结构与静态检查

检查交付目录完整性、必填文件、广播逻辑实现点是否齐备：

```bash
python3 scripts/check_project.py
```

### 5.2 Broadcast 逻辑验证（CPU 侧，无需昇腾硬件）

`scripts/test_broadcast.py` 用纯 Python 复现了 Host 侧 `InferShape`/`Tiling` 与 Kernel 侧的广播寻址算法，构造多组 4 维用例验证：

- 非法 shape（不满足 Broadcast 关系）被正确拒绝；
- 输出 shape 等于两输入 Broadcast 后的 shape；
- 按步长寻址时，`self`/`other` 的源元素下标与逐维广播展开结果一致；
- GCD 结果与标准欧几里得算法一致。

```bash
python3 scripts/test_broadcast.py
```

### 5.3 昇腾环境实机验证（可选）

在有昇腾硬件的环境中，可通过 CANN 的 `msopst`（算子 ST 测试）或 ACL 单算子调用方式下发用例验证。用例示例：

| self shape | other shape | 期望 out shape |
| ---------- | ----------- | -------------- |
| [2,1,4,1]  | [2,3,1,2]   | [2,3,4,2]      |
| [1,1,1,1]  | [5,2,3,7]   | [5,2,3,7]      |
| [4,4,4,4]  | [4,4,4,4]   | [4,4,4,4]      |

## 6. 实现要点

- **Host 侧**：`InferShapeFunc` 校验两输入为 4 维且满足 Broadcast 关系，写出输出 shape；`Gcd123TilingFunc` 计算输出元素总数、两输入在广播下的访问步长（广播维步长为 0），打包进 tiling 数据下发。
- **Kernel 侧**：多核按输出元素总数均分任务；对每个输出扁平下标，先分解为 4 维下标，再乘以广播步长得到 `self`/`other` 的源下标，读取 fp16 值转整型后用欧几里得算法求 GCD，结果写回 `out`。
