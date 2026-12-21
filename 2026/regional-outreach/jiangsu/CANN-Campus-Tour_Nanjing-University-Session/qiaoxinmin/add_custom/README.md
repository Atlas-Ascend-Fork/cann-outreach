# add_custom 算子工程

## 算子功能

`add_custom` 是一个基于 Ascend C 编程语言实现的自定义算子，对两个输入张量 `x` 和 `y` 执行逐元素加法运算，返回结果张量 `z`。

**数学公式：**
```
z = x + y
```

**张量规格：**
- **输入：** `x`, `y`（2 维张量，形状为 `[N2, N1]`）
- **输出：** `z`（2 维张量，形状与输入相同 `[N2, N1]`）
- **数据类型：** `float16`（半精度浮点数）
- **数据格式：** `ND`（标准多维数组格式）

**使用场景：**
- 神经网络中的残差连接（Residual Connection）
- 特征图融合（Feature Fusion）
- 张量相加运算（Element-wise Addition）

## 适用环境

### 硬件要求
- **Ascend NPU 设备**：昇腾 310/910 系列处理器
- **主机架构**：aarch64（ARM64）或 x86_64

### 软件依赖
- **CANN Toolkit**：>= 6.0（推荐 7.0 或更高版本）
  - 包含 Ascend C 编译器 `ccec`
  - 包含 ACL（AscendCL）运行时库
- **操作系统**：EulerOS 2.8+、Ubuntu 18.04+、CentOS 7.6+
- **编译器**：g++ 4.8.5+（支持 C++17）
- **构建工具**：CMake 3.10+
- **Python**：3.7+（用于测试脚本）
- **Python 依赖**：numpy

### 环境变量配置
在使用本算子前，需要配置 CANN 环境变量：

```bash
export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
export PATH=$ASCEND_TOOLKIT_HOME/bin:$PATH
export LD_LIBRARY_PATH=$ASCEND_TOOLKIT_HOME/lib64:$LD_LIBRARY_PATH
export PYTHONPATH=$ASCEND_TOOLKIT_HOME/pythonsite:$PYTHONPATH
```

建议将上述配置添加到 `~/.bashrc` 或 `~/.bash_profile` 中。

## 工程目录结构

```
add_custom/
├── op_host/                  # Host 侧实现
│   ├── add_custom.cpp        # Host 算子主文件（InferShape、Tiling、注册）
│   └── add_custom_tiling.h   # Tiling 数据结构定义
├── op_kernel/                 # Kernel 侧实现
│   ├── add_custom.h          # Kernel 类定义
│   ├── add_custom.cpp        # Kernel 主实现（入口函数）
│   └── add_custom_kernel_impl.cpp  # Kernel 核心逻辑详细实现
├── scripts/                  # 测试与验证脚本
│   ├── test_add_custom.py   # ACL 接口测试脚本
│   ├── verify_add_custom.py # CPU 参考验证脚本
│   └── run_hardware_test.sh # 硬件测试运行脚本
├── build.sh                  # 构建入口脚本
├── CMakeLists.txt            # CMake 构建配置
└── README.md                 # 本文档
```

## 编译命令

### 快速开始

```bash
# 1. 进入工程目录
cd add_custom

# 2. 添加执行权限
chmod +x build.sh scripts/*.sh

# 3. 运行构建脚本
bash build.sh
```

### 详细编译步骤

#### 方法一：使用构建脚本（推荐）

```bash
# Release 构建（默认）
bash build.sh

# Debug 构建
bash build.sh --debug

# 清理后重新构建
bash build.sh --clean

# 显示详细编译信息
bash build.sh --verbose

# 组合选项
bash build.sh --debug --clean --verbose
```

#### 方法二：手动 CMake 构建

```bash
# 创建构建目录
mkdir -p build && cd build

# CMake 配置
cmake -DCMAKE_BUILD_TYPE=Release ..

# 编译
make -j$(nproc)

# 返回工程根目录
cd ..
```

### 编译产物

构建完成后，产物位于 `build/` 目录：

```
build/
├── lib/
│   ├── libadd_custom_host.so    # Host 侧动态库
│   └── add_custom_kernel.o     # Kernel 侧目标文件
└── bin/                        # （可选）可执行文件
```

### 编译故障排查

| 问题 | 解决方案 |
|------|----------|
| `ASCEND_TOOLKIT_HOME not set` | 配置 CANN 环境变量（见上文） |
| `ccec: command not found` | 检查 CANN Toolkit 安装，确保 `bin/` 在 `PATH` 中 |
| `cmake: command not found` | 安装 CMake：`sudo apt-get install cmake` |
| `g++: command not found` | 安装 g++：`sudo apt-get install g++` |
| Kernel 编译失败 | 检查 `op_kernel/` 中的代码语法，查看 CANN 版本兼容性 |

## 验证方法

### 方法一：CPU 参考验证（无需硬件）

在开发阶段，可以使用 CPU 参考实现验证算子逻辑的正确性：

```bash
# 基本验证（默认形状 [4, 8]）
python3 scripts/verify_add_custom.py

# 指定形状验证
python3 scripts/verify_add_custom.py --n2 16 --n1 32

# 运行边界条件测试
python3 scripts/verify_add_custom.py --edge-cases

# 生成测试数据供硬件测试使用
python3 scripts/verify_add_custom.py --n2 4 --n1 8 --generate-data

# 组合选项
python3 scripts/verify_add_custom.py --n2 8 --n1 16 --seed 123 --generate-data
```

**输出示例：**
```
=== add_custom 算子验证 ===
形状：[4, 8]，随机种子：42

--- 验证形状 [4, 8] ---
✓ 形状 [4, 8] 验证通过

=== 验证结果 ===
✓ 所有验证通过
```

### 方法二：硬件测试（需要 Ascend 设备）

在有 NPU 设备的环境上运行完整硬件测试：

```bash
# 运行硬件测试脚本
bash scripts/run_hardware_test.sh

# 跳过算子编译（假设已编译）
bash scripts/run_hardware_test.sh --skip-build

# 指定测试形状
bash scripts/run_hardware_test.sh --test-shape 16 32

# 组合选项
bash scripts/run_hardware_test.sh --skip-build --test-shape 8 16
```

**硬件测试流程：**
1. 环境检查（CANN、Python、设备）
2. 算子编译（如果未跳过）
3. CPU 参考验证
4. 生成测试数据
5. 硬件测试执行
6. 结果对比

### 方法三：ACL 接口测试（完整集成测试）

使用 ACL（AscendCL）接口进行端到端测试：

```bash
# 确保已编译算子并生成模型文件
bash build.sh

# 运行 ACL 测试脚本
python3 scripts/test_add_custom.py
```

**注意：** ACL 测试需要：
- 已编译的算子模型文件（`.om` 格式）
- 正确的 ACL 环境配置
- 可用的 Ascend 设备

### 验证结果对比

硬件测试完成后，对比硬件输出与 CPU 参考结果：

```python
import numpy as np

# 读取 CPU 参考结果
z_expected = np.load('./test_data/z_4x8.npy')

# 读取硬件输出（假设已保存到文件）
z_actual = np.load('./test_data/z_4x8_hardware.npy')

# 对比结果
if np.array_equal(z_actual, z_expected):
    print("✓ 硬件输出与 CPU 参考结果完全一致")
else:
    diff = np.abs(z_actual.astype(np.float32) - z_expected.astype(np.float32))
    print(f"✗ 结果不一致，最大差异：{np.max(diff)}")
```

## 算子集成

### 集成到 MindSpore

```python
import mindspore as ms
import mindspore.nn as nn
from mindspore import Tensor
import numpy as np

# 加载自定义算子（假设已编译为 .om 文件）
# 具体集成方式取决于 MindSpore 版本和自定义算子加载机制

class AddCustomNet(nn.Cell):
    def construct(self, x, y):
        # 调用自定义算子
        # 此处为伪代码，实际应使用 MindSpore 的自定义算子接口
        z = add_custom_op(x, y)
        return z

# 测试
net = AddCustomNet()
x = Tensor(np.random.randn(4, 8).astype(np.float16), ms.float16)
y = Tensor(np.random.randn(4, 8).astype(np.float16), ms.float16)
z = net(x, y)
```

### 集成到 PyTorch（通过 torch_npu）

```python
import torch
import torch_npu

# 注册自定义算子（具体方式取决于 torch_npu 版本）
# 此处为概念性示例

# 测试
x = torch.randn(4, 8, dtype=torch.float16).npu()
y = torch.randn(4, 8, dtype=torch.float16).npu()
z = add_custom_torch(x, y)  # 自定义算子调用
```

## 性能优化建议

1. **分块大小调优**：根据 UB 容量调整 `blockSize`，充分利用内存带宽
2. **多核并行**：调整 `blockDim` 参数，使用更多 NPU 核心
3. **数据对齐**：确保输入输出数据对齐，避免非对齐访问性能损失
4. **内存复用**：在多个算子组合使用时，复用中间结果的 UB 空间

## 常见问题

### Q1: 如何支持 float32 或 bfloat16？

修改 `op_host/add_custom.cpp` 中的数据类型检查，并在 `op_kernel/add_custom.cpp` 中使用对应的数据类型（`float` 或 `bfloat16_t`）。

### Q2: 如何处理非 2 维张量？

修改 `InferShapeAddCustom` 函数中的维度检查逻辑，并在 Kernel 侧调整数据访问模式。

### Q3: 如何支持广播机制？

需要在 Tiling 函数中添加广播逻辑，计算输入输出的实际形状映射关系。

### Q4: 编译时提示找不到 `kernel_operator.h`？

确保 CANN Toolkit 已正确安装，且 `ASCEND_TOOLKIT_HOME` 环境变量指向正确的安装路径。

## 技术支持

- **CANN 文档**：https://www.hiascend.com/document
- **Ascend C 指南**：CANN Toolkit 文档中的 "Ascend C 编程指南"
- **问题反馈**：提交 Issue 到项目仓库

## 版本历史

- **v1.0.0**（2026-12-18）
  - 初始版本
  - 支持 float16 数据类型的 2 维逐元素加法
  - 提供完整的构建、测试、验证脚本

## 许可证

本项目遵循 Apache License 2.0 许可证。详见 LICENSE 文件。

---

**注意：** 本算子工程仅为示例和教学用途。生产环境使用时，请根据具体需求进行充分的测试和优化。