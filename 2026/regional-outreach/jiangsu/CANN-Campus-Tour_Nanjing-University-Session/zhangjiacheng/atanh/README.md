# atanh 算子工程（Ascend C）

## 算子功能

对输入张量逐元素计算反双曲正切函数：

```
atanh(x) = 0.5 * ln((1 + x) / (1 - x)),  x ∈ (-1, 1)
```

边界行为：

| 输入 x        | 输出 y   |
|-------------|---------|
| x ∈ (-1, 1)  | atanh(x) |
| x = 1        | +inf    |
| x = -1        | -inf    |
| \|x\| > 1    | NaN     |

## 算子规格

- **算子名称**: `atanh`
- **输入**: `x`，float16，4 维 ND 格式，Shape 为 `[N4, N3, N2, N1]`
- **输出**: `y`，float16，与输入同 Shape
- **计算流程**: half 输入 → 转 float 提升精度 → 按公式 `0.5 * ln((1+x)/(1-x))` 计算 → 转回 half 输出
- **分块策略**: 按 256B 对齐分块（float16 每块 128 个元素），逐块搬运与计算

## 适用环境

- **硬件**: Atlas 系列 AI 处理器（Ascend310B 等，以实际 CANN 支持为准）
- **软件**: CANN Toolkit（需设置 `ASCEND_TOOLKIT_HOME` 或 `ASCEND_HOME_PATH` 环境变量）
- **编译工具**: cmake >= 3.16，bash

## 工程目录结构

```
atanh_op/
├── build.sh              # 构建入口脚本
├── CMakeLists.txt        # 顶层构建配置
├── README.md             # 本说明文件
├── op_host/             # Host 侧实现
│   ├── atanh.cpp        # 算子原型注册、Shape/dtype 推导、Tiling 函数
│   ├── atanh_tiling.h   # Tiling 参数定义（Host/Kernel 共用）
│   ├── atanh_tiling.cpp # Tiling 计算实现
│   └── CMakeLists.txt   # Host 侧构建规则
├── op_kernel/            # Kernel 侧实现
│   ├── atanh.cpp        # 核函数实现（half→float→计算→half）
│   └── CMakeLists.txt   # Kernel 侧构建规则
└── scripts/             # 辅助脚本与测试脚本
    ├── verify_atanh.py  # Python 验证脚本（NPU vs numpy 对比）
    └── run_st_case.sh   # ST 测试运行脚本
```

## 编译命令

### 1. 设置环境变量

```bash
# 设置 CANN Toolkit 安装路径（二选一）
export ASCEND_TOOLKIT_HOME=/path/to/ascend-toolkit
# 或
export ASCEND_HOME_PATH=/path/to/ascend-toolkit
```

### 2. 执行构建

```bash
cd atanh_op
./build.sh
```

构建成功后，在 `build_out/` 目录下生成自定义算子安装包：

```
build_out/custom_opp_<target_os>_<target_architecture>.run
```

### 3. 部署算子包

```bash
# 安装到 CANN 默认路径
./build_out/custom_opp_<target_os>_<target_architecture>.run

# 或安装到自定义路径
./build_out/custom_opp_<target_os>_<target_architecture>.run --install-path=/path/to/install
```

## 验证方法

### 方法一：Python 验证脚本（推荐）

```bash
cd atanh_op/scripts

# 使用默认 Shape [2, 3, 4, 5] 验证
python3 verify_atanh.py

# 自定义 Shape 与容差
python3 verify_atanh.py --shape 4 3 2 1 --atol 1e-4 --rtol 1e-4
```

脚本将在 NPU 上运行 atanh 算子，并与 numpy 参考实现对比结果，输出验证通过/失败。

### 方法二：ST 测试用例

```bash
cd atanh_op/scripts

# 使用默认测试用例目录
./run_st_case.sh

# 或指定测试用例目录
./run_st_case.sh /path/to/test_cases
```

### 方法三：单算子 API 调用示例

部署算子包后，可在 C++ 或 Python 中通过 aclnn 单算子 API 调用：

```python
import npu

# 准备输入
x = npu.from_numpy(input_array)  # float16, 4 维

# 调用 atanh
y = npu.atanh(x)

# 搬回结果
result = y.to("cpu").numpy()
```

## 注意事项

1. **输入范围**: 当 `|x| >= 1` 时输出为 `inf` 或 `NaN`，验证脚本默认使用 `(-0.99, 0.99)` 范围内的随机数据。
2. **精度**: 中间计算使用 float32 提升精度，最终输出为 float16，数值对比容差建议 `atol=1e-3, rtol=1e-3`。
3. **Shape 约束**: 输入必须为 4 维，Host 侧 Tiling 函数会校验维度数量。
4. **单核处理**: 当前实现为单核（`SetBlockDim(1)`），如需多核并行可在 Tiling 函数中调整分核策略。
