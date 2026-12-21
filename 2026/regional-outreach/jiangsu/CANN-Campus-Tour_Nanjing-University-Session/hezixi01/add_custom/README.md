# add_custom 算子

## 算子功能

对两个输入张量 x、y 执行逐元素加法，返回结果张量 z。

数学公式：

$$
z = x + y
$$

- 输入：x、y，均为 2 维张量，形状 `[N2, N1]`，数据类型 `float16`，数据格式 ND。
- 输出：z，形状与输入一致 `[N2, N1]`，数据类型 `float16`。

## 适用环境

- 昇腾 AI 处理器（Ascend NPU）
- CANN（Compute Architecture for Neural Networks）开发环境
- Ascend C 编译器及工具链
- 需配置环境变量 `ASCEND_TOOLKIT_HOME`（或 `ASCEND_HOME_PATH`）

## 工程目录结构

```
add_custom/
├── op_host/                  # Host 侧实现
│   ├── add_custom.ascendc   # Host 侧算子注册与推导实现
│   ├── add_custom_tiling.h  # Tiling 参数定义
│   └── add_custom_tiling.cc # Tiling 实现入口
├── op_kernel/                # Kernel 侧实现
│   ├── add_custom_kernel.h  # Kernel 头文件
│   └── add_custom_kernel.cc # Kernel 实现入口
├── scripts/                  # 辅助脚本及测试/验证脚本
│   ├── gen_test_data.py     # 测试数据生成脚本
│   ├── test_add_custom.py   # 算子验证脚本
│   └── run_test.sh          # 验证入口脚本
├── build.sh                  # 构建入口
├── CMakeLists.txt             # 构建配置
└── README.md                 # 本文档
```

## 编译命令

```bash
# 进入工程根目录
cd <工程根目录>

# 执行构建
bash build.sh
```

构建完成后产物位于 `build/` 目录。

## 验证方法

1. 生成测试数据：

```bash
python3 scripts/gen_test_data.py --data_dir scripts/test_data --rows 4 --cols 4
```

2. 运行验证脚本：

```bash
bash scripts/run_test.sh
```

验证脚本会读取测试数据、计算预期结果并对比，输出 `[SUCCESS]` 表示验证通过。

## 说明

- 本算子为逐元素加法，x 与 y 的 shape 必须完全一致。
- 数据类型固定为 `float16`，计算在 float32 精度下进行以避免溢出，最终结果转回 float16。
- 支持 2 维 ND 数据格式，分块策略根据芯片核数自动计算。