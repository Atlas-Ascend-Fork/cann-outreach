# add_custom Operator

## Overview

`add_custom` 是一个基于 Ascend C 编程语言实现的逐元素加法算子。该算子对两个输入张量 x 和 y 执行元素级加法运算，返回结果张量 z，数学公式为 `z = x + y`。

### 算子特性

- **功能**: 逐元素加法 (Element-wise Addition)
- **数学公式**: `z = x + y`
- **输入形状**: 2D 张量 `[N2, N1]`
- **数据类型**: float16 (半精度浮点数)
- **数据格式**: ND (标准多维数组格式)
- **输出**: 结果张量 z，形状与输入相同 `[N2, N1]`

## 适用环境

### 硬件要求
- Ascend 910 AI 处理器
- Ascend 310 AI 处理器（兼容）

### 软件要求
- CANN (Compute Architecture for Neural Networks) Toolkit 6.0 或更高版本
- Ascend C 编译器
- CMake 3.10 或更高版本
- GCC 7.3.0 或更高版本（支持 C++17）

### 环境变量配置
在使用前，需要配置以下环境变量：

```bash
export ASCEND_HOME=/usr/local/Ascend/ascend-toolkit/latest
export PATH=$ASCEND_HOME/compiler/ccec_compiler/bin:$PATH
export LD_LIBRARY_PATH=$ASCEND_HOME/lib64:$LD_LIBRARY_PATH
```

## 项目结构

```
add_custom_op/
├── op_host/                 # Host 侧实现
│   ├── add_custom_op.cpp   # Host 算子逻辑
│   └── add_custom_tiling.h  # Tiling 参数定义
├── op_kernel/              # Kernel 侧实现
│   └── add_custom_kernel.cpp # Kernel 核函数
├── scripts/                 # 辅助脚本
│   ├── build_simple.sh     # 简单构建脚本
│   ├── verify_operator.sh  # 验证脚本
│   └── test_add_custom.py  # 测试数据生成
├── build.sh                 # 主构建脚本
├── CMakeLists.txt          # CMake 构建配置
└── README.md              # 本文档
```

## 编译方法

### 方法一：使用 CMake 构建（推荐）

```bash
# 进入项目目录
cd add_custom_op

# 执行构建脚本
./build.sh

# 或手动构建
mkdir -p build && cd build
cmake ..
make -j$(nproc)
make install
```

### 方法二：快速构建

```bash
# 使用简单构建脚本
./scripts/build_simple.sh
```

### 编译选项

- `build.sh Release`: 构建 Release 版本（默认）
- `build.sh Debug`: 构建 Debug 版本

## 验证方法

### 1. 生成测试数据

```bash
python3 scripts/test_add_custom.py
```

这将在 `scripts/data/` 目录下生成测试数据文件：
- `input_x.bin`: 输入张量 x
- `input_y.bin`: 输入张量 y
- `output_z.bin`: 输出张量 z（需要算子执行后生成）

### 2. 执行算子验证

```bash
# 运行验证脚本
./scripts/verify_operator.sh
```

验证脚本会：
1. 检查算子是否正确实现
2. 验证计算结果是否符合 `z = x + y`
3. 输出误差统计信息

### 3. 精度验证

由于使用 float16 数据类型，建议验证时设置合理的精度容差：
- 推荐容差: `1e-3`
- 最大允许误差: `1e-2`

## 使用说明

### 在 Ascend 应用中调用算子

```cpp
// 示例代码
#include "add_custom_tiling.h"

// 创建算子实例
auto op = std::make_shared<AddCustomOp>();

// 设置输入输出
op->SetInput("x", input_x);
op->SetInput("y", input_y);
op->SetOutput("z", output_z);

// 执行算子
op->Run();
```

### Python 接口（如果使用 MindSpore）

```python
import mindspore as ms
from mindspore import Tensor
import numpy as np

# 准备输入数据
x = Tensor(np.random.randn(1024, 512).astype(np.float16), ms.float16)
y = Tensor(np.random.randn(1024, 512).astype(np.float16), ms.float16)

# 执行加法运算
z = x + y
```

## 性能优化建议

1. **Tiling 优化**: 根据实际硬件资源调整 tile 大小，默认值为 65536 元素
2. **内存对齐**: 确保输入输出张量地址对齐到 512 字节边界
3. **批量处理**: 对于大数据量，考虑使用批量处理提升性能

## 常见问题

### Q: 如何处理非 2D 输入？
A: 当前版本仅支持 2D 输入。对于更高维度输入，请先 reshape 为 2D。

### Q: 支持其他数据类型吗？
A: 当前版本仅支持 float16。如需支持其他类型，需要修改算子实现。

### Q: 如何处理形状不匹配的输入？
A: 算子会验证输入形状，如果 x 和 y 的形状不匹配，会返回错误。

## 开发团队

- 开发日期: 2026-12-13
- 版本: 1.0.0
- 基于: Ascend C 1.0

## 许可证

本项目遵循相应的开源许可证协议。

## 更新日志

### v1.0.0 (2026-12-13)
- 初始版本发布
- 实现基本的逐元素加法功能
- 支持 float16 数据类型
- 完整的构建和测试脚本