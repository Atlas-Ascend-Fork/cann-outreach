# add_custom 算子工程

## 算子功能

对两个输入张量 x、y 执行逐元素加法，返回结果张量 z。

**数学公式：** z = x + y

**张量约束：**
- x、y、z 均为 2 维张量，Shape 为 [N2, N1]
- 数据类型：float16（half）
- 数据格式：ND（连续存储）

## 适用环境

| 依赖项 | 版本要求 |
|--------|----------|
| CANN Toolkit | >= 7.0 |
| 编译环境 | x86_64 Linux 或 Ascend 开发板 |
| 编译器 | msopst（Ascend C 编译器） |
| 构建工具 | CMake >= 3.16, GNU Make |

**环境变量：**
- `ASCEND_TOOLKIT_HOME`：CANN 安装路径（默认 `/usr/local/Ascend/ascend-toolkit/latest`）

## 工程结构

```
add_custom_op/
├── op_host/                  # Host 侧实现
│   ├── add_custom_op_host.cpp  # 算子注册、InferShape、InferDataType
│   ├── add_custom_tiling.h     # Tiling 数据结构与常量
│   └── add_custom_tiling.cpp   # Tiling 计算逻辑
├── op_kernel/               # Kernel 侧实现
│   └── add_custom_kernel.cpp  # 核函数：逐元素加法计算
├── scripts/                 # 辅助与测试脚本
│   ├── gen_data.sh           # 生成测试数据
│   ├── run_test.sh          # 执行算子验证
│   └── verify_result.sh    # 校验计算结果
├── build.sh                # 构建入口
├── CMakeLists.txt           # 构建配置
└── README.md                # 本文件
```

## 编译命令

```bash
# 1. 设置 CANN 环境变量
export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest

# 2. 执行构建（默认 Release 模式）
cd add_custom_op
bash build.sh

# 或指定构建类型
bash build.sh Debug
```

构建产物位于 `build/add_custom_op.so`。

## 验证方法

```bash
# 1. 生成测试数据（默认 Shape [128, 128]）
bash scripts/gen_data.sh 128 128

# 2. 执行算子验证
bash scripts/run_test.sh 128 128

# 3. 校验计算结果（float16 容差 1e-3）
bash scripts/verify_result.sh 1e-3
```

验证流程：
1. `gen_data.sh` 生成随机 float16 数据 x、y 及期望结果 z_expected
2. `run_test.sh` 加载算子并执行计算，输出 z_actual
3. `verify_result.sh` 比对 z_actual 与 z_expected，输出最大/平均误差

## 算子注册信息

- **算子名称：** add_custom
- **输入：** x (float16, [N2, N1]), y (float16, [N2, N1])
- **输出：** z (float16, [N2, N1])
- **Tiling 参数：** 包含 N2、N1、singleCoreSize、totalRepeatTime、realInputSize、coreNum