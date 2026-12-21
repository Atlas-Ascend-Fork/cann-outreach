# relu 算子工程

## 算子功能

`relu` 是一个基于 Ascend C 编程语言实现的 ReLU 激活函数算子。

**数学公式**: z = relu(x) = max(0, x)

**输入输出**:
- `x`: 输入张量，Shape 为 [N4, N3, N2, N1]（4维），数据类型为 float16，数据格式为 ND
- `z`: 输出张量，Shape 为 [N4, N3, N2, N1]（4维），数据类型为 float16，数据格式为 ND

**功能描述**: 对输入张量 x 执行 ReLU 激活函数计算，返回结果张量 z。

**ReLU 函数定义**:
- relu(x) = x  当 x > 0
- relu(x) = 0  当 x <= 0

**特性**:
- 将负值映射为 0
- 保持正值不变
- 广泛用作神经网络中的激活函数
- 计算简单高效，适合硬件加速

## 适用环境

- **硬件平台**: 华为 Ascend NPU（昇腾 AI 处理器）
- **软件栈**: CANN (Compute Architecture for Neural Networks)
- **编程语言**: Ascend C
- **依赖版本**: 
  - CANN Toolkit 6.0 及以上版本
  - 需要设置环境变量 `ASCEND_TOOLKIT_BASE` 指向 CANN 安装路径

## 工程目录结构

```
relu_op/
├── op_host/              # Host 侧实现
│   ├── relu.cpp              # 算子定义和注册
│   └── relu_tiling.cpp        # Tiling 分核逻辑
├── op_kernel/            # Kernel 侧实现
│   └── relu.cpp              # 算子核函数实现
├── scripts/             # 辅助脚本
│   ├── test_relu.sh         # 功能测试脚本
│   ├── validate_relu.sh     # 设备验证脚本
│   └── gen_data.sh           # 测试数据生成脚本
├── CMakeLists.txt       # CMake 构建配置
├── build.sh             # 构建入口脚本
└── README.md             # 工程说明文档（本文件）
```

## 编译命令

### 1. 设置环境变量

```bash
export ASCEND_TOOLKIT_BASE=/path/to/ascend/toolkit
```

### 2. 构建算子

```bash
# 进入工程目录
cd relu_op

# 执行构建脚本
./build.sh

# 或使用自定义构建类型
./build.sh Debug
./build.sh Release
```

### 3. 手动构建（可选）

```bash
mkdir -p build && cd build
cmake3 -DCMAKE_BUILD_TYPE=Release ..
make -j$(nproc)
make install
```

构建产物将输出到 `output/lib/` 目录：
- `librelu_host.so`: Host 侧动态库
- `librelu_kernel.so`: Kernel 侧动态库

## 验证方法

### 方法一：使用测试脚本

```bash
# 进入 scripts 目录
cd scripts

# 运行功能测试
./test_relu.sh

# 运行设备验证（需要在有 NPU 设备的环境中）
./validate_relu.sh

# 生成测试数据（指定4维 shape）
./gen_data.sh 4 8 16 32
```

### 方法二：手动验证

1. **生成测试数据**:
```bash
cd scripts
./gen_data.sh 4 8 16 32 /tmp/test_data
```

**注意**: 测试数据应包含正值、负值和零值，以全面测试 ReLU 的功能。

2. **加载数据并运行算子**:
使用 CANN 提供的算子测试框架或推理引擎加载数据，执行算子计算。

3. **验证结果**:
比对算子输出与预期结果 `z = relu(x)`，确保：
   - 负值被正确置为 0
   - 正值保持不变
   - 零值保持为 0

### 方法三：集成到推理流程

将编译生成的算子库集成到昇腾推理应用中，通过完整的推理流程验证算子功能。ReLU 是神经网络中最常用的激活函数，集成后可以通过端到端推理验证其正确性。

## 算子特性

- **数据类型支持**: float16
- **Shape 支持**: 4 维张量 [N4, N3, N2, N1]
- **数据格式**: ND（标准行优先格式）
- **分核策略**: 自动根据核数和总元素数计算每个核的处理负载
- **性能优化**: 
  - 支持多核并行计算
  - 使用 TQue 进行高效的数据搬运
  - 支持尾部数据处理
  - ReLU 计算轻量高效

## 注意事项

1. **Shape 限制**: 当前实现仅支持 4 维张量，输入必须为 [N4, N3, N2, N1] 形状
2. **数据类型**: 仅支持 float16，不支持其他数据类型
3. **数据格式**: 仅支持 ND 格式
4. **环境变量**: 编译和运行前必须正确设置 `ASCEND_TOOLKIT_BASE`
5. **设备要求**: 运行时需要可用的昇腾 NPU 设备

## 开发说明

### Host 侧实现
- `op_host/relu.cpp`: 定义算子接口、输入输出、Shape 推导
- `op_host/relu_tiling.cpp`: 实现 tiling 逻辑，计算分核参数

### Kernel 侧实现
- `op_kernel/relu.cpp`: 实现核函数，执行实际的 ReLU 计算
- 使用 Ascend C 提供的 API 进行数据搬运和计算
- 支持多核并行和尾部数据处理

### Tiling 策略
- 根据输入 shape 计算总元素数
- 按核数均分计算负载
- 支持尾部元素处理（当总元素数不能被核数整除时）
- 使用 64 元素作为单次处理单元（可根据 UB 大小调整）

## 测试用例说明

测试脚本中包含以下测试用例：
- **small**: 2x2x2x2（小尺寸测试）
- **medium**: 4x8x16x32（中等尺寸测试）
- **large**: 2x4x32x64（大尺寸测试）
- **custom**: 自定义 shape（通过参数指定）

### 数据生成特点
- 生成包含正负值的随机数据（范围放大至 [-5, 5]）
- 统计负值、零值、正值的数量
- 验证 ReLU 将负值正确置为 0 的行为

## ReLU 在神经网络中的应用

ReLU（Rectified Linear Unit）是最常用的激活函数之一，广泛应用于：
- **卷积神经网络（CNN）**: 作为卷积层的激活函数
- **全连接网络（FCN）**: 作为全连接层的激活函数
- **深度神经网络**: 深层网络中的非线性变换

**优势**:
- 计算简单，前向传播和反向传播都很快
- 缓解梯度消失问题（相比 sigmoid 和 tanh）
- 稀疏激活，提高计算效率

**变体**:
- Leaky ReLU: f(x) = max(0.01x, x)
- Parametric ReLU: f(x) = max(ax, x)，a 为可学习参数
- ELU: Exponential Linear Unit

## 故障排除

### 编译错误

**问题**: 找不到 `ccec` 或 `ccecc` 编译器
**解决**: 确认 `ASCEND_TOOLKIT_BASE` 环境变量设置正确，且 CANN Toolkit 已正确安装

### 运行时错误

**问题**: 设备不可用
**解决**: 使用 `npi-smi` 检查 NPU 设备状态，确认设备驱动已正确安装

**问题**: Shape 错误
**解决**: 确认输入张量为 4 维，且维度大小大于 0

**问题**: 结果不正确
**解决**: 检查数据是否正确加载，确认输入数据范围合理（包含正负值）

## 参考资料

- [Ascend C 编程指南](https://www.hiascend.com/document)
- [CANN 算子开发文档](https://www.hiascend.com/document)
- [昇腾 AI 处理器文档](https://www.hiascend.com/hardware)
- [ReLU 激活函数](https://en.wikipedia.org/wiki/ReLU)
- [神经网络激活函数](https://en.wikipedia.org/wiki/Activation_function)

## 许可证

本项目遵循 CANN 软件栈的许可证条款。

## 联系方式

如有问题或建议，请联系算子开发团队。

---

**版本**: 1.0  
**最后更新**: 2026-12-13  
**适配平台**: Ascend NPU + CANN 6.0+