# atanh 算子工程

基于 Ascend C 框架开发的 `atanh` 算子，用于计算输入张量的双曲反正切值。

## 算子功能

### 数学定义

`atanh(x)` 计算输入 `x` 的双曲反正切值（arctanh），公式为：

```
atanh(x) = 0.5 * ln((1 + x) / (1 - x))
```

### 算子规格

- **算子名称**: atanh
- **输入**: 1 个输入张量
- **输出**: 1 个输出张量
- **Shape**: 4 维，如 `[N4, N3, N2, N1]`
- **数据类型**: float16
- **数据格式**: ND（标准多维张量格式）

### 数值范围

- **输入范围**: `[-1, 1]`（开区间）
  - 当 `|x| < 1` 时，输出为有限实数
  - 当 `x = 1` 时，输出为 `+inf`
  - 当 `x = -1` 时，输出为 `-inf`
  - 当 `|x| > 1` 时，输出为 `NaN`（未定义）
  
- **输出范围**: `(-inf, +inf)`

### 特殊值处理

- `NaN` 输入返回 `NaN`
- `±1` 输入返回 `±inf`
- `±0` 输入返回 `±0`

## 适用环境

### 硬件要求

- **Ascend 芯片**: Ascend 910 系列或兼容设备
- **AI Core 数量**: 默认 20 核（可配置）

### 软件要求

- **CANN 版本**: Ascend CANN Toolkit 6.0 或更高版本
- **操作系统**: Linux (aarch64 或 x86_64)
- **编译器**: 支持 C++17 的编译器（GCC 7.3+）
- **Python**: Python 3.7+（用于测试脚本）

### 依赖库

- `libacl.so`: Ascend Computing Language 库
- `libascendcl.so`: Ascend CL 库
- NumPy (Python): 用于测试数据生成和验证

## 工程目录结构

```
atanh/
├── op_host/              # Host 侧实现
│   ├── atanh_host.cpp          # 算子注册与执行入口
│   ├── atanh_tiling.h          # Tiling 配置定义
│   └── atanh_tiling.cpp        # Tiling 实现（分块策略）
├── op_kernel/            # Kernel 侧实现
│   ├── atanh_kernel.h          # Kernel 声明与入口
│   └── atanh_kernel.cpp        # Kernel 计算逻辑
├── scripts/             # 辅助脚本
│   ├── generate_test_data.py   # 测试数据生成
│   ├── verify_result.py        # 结果验证
│   └── README.md          # 脚本使用说明
├── CMakeLists.txt       # CMake 构建配置
├── build.sh            # 构建入口脚本
└── README.md            # 本文档
```

## 编译命令

### 快速开始

```bash
# 1. 设置 CANN 环境变量（如果尚未设置）
export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest

# 2. 进入工程目录
cd atanh

# 3. 执行构建
./build.sh
```

### 详细构建步骤

```bash
# 创建构建目录
mkdir -p build && cd build

# 配置 CMake
cmake -DCMAKE_BUILD_TYPE=Release ..

# 编译
make -j$(nproc)

# 安装（可选）
make install
```

### 构建产物

- `libatanh_kernel.so`: Kernel 侧动态库（设备代码）
- `libatanh_host.so`: Host 侧动态库（主机代码）

### 自定义构建参数

```bash
# Debug 构建
./build.sh Debug

# 指定 CANN 路径
export ASCEND_TOOLKIT_HOME=/path/to/ascend-toolkit
./build.sh Release

# 指定安装路径
cmake -DCMAKE_INSTALL_PREFIX=/usr/local ..
make install
```

## 验证方法

### 1. 生成测试数据

```bash
# 使用默认 shape [2, 3, 4, 5]
python3 scripts/generate_test_data.py

# 自定义 shape
python3 scripts/generate_test_data.py --shape 4 8 16 32

# 指定输出目录
python3 scripts/generate_test_data.py --shape 2 2 4 4 --output-dir my_test
```

**生成文件**:
- `input.bin`: 随机输入的 fp16 二进制数据
- `output_expected.bin`: 期望输出的 fp16 二进制数据
- `shape.txt`: 形状信息

### 2. 运行算子

将算子集成到推理框架后，运行以下命令生成实际输出：

```bash
# 假设算子已注册到框架
# 框架运行后应在测试目录生成 output.bin
```

### 3. 验证结果

```bash
# 使用默认容限验证
python3 scripts/verify_result.py --output-dir test_data

# 自定义容限（fp16 建议 atol >= 1e-3）
python3 scripts/verify_result.py --output-dir test_data --atol 1e-2 --rtol 1e-2
```

**验证输出示例**:
```
============================================================
atanh Operator Verification Report
============================================================
Shape: (2, 3, 4, 5)
Total elements: 120

Absolute Error Statistics:
  Max absolute error:  1.234e-04
  Mean absolute error: 5.678e-05

Relative Error Statistics:
  Max relative error:  2.345e-03
  Mean relative error: 1.234e-04

Tolerance: atol=0.001, rtol=0.001
Verification result: PASS
============================================================
```

### 4. 批量测试

```bash
# 测试多个 shape
for shape in "2 3 4 5" "4 8 16 32" "1 1 10 100"; do
    python3 scripts/generate_test_data.py --shape "$shape"
    # 运行算子...
    python3 scripts/verify_result.py
done
```

## 性能优化

### Kernel 侧优化

1. **向量化处理**: 每次处理 128 个元素，充分利用 AI Core 的向量计算能力
2. **双缓冲机制**: 输入输出使用双缓冲，提升流水线效率
3. **分块策略**: 根据 AI Core 数量动态分配计算任务，实现负载均衡

### Tiling 配置

- `blockSize`: 128（单块处理元素数）
- `coreNum`: 20（默认 AI Core 数量）
- `perBlockIter`: 动态计算，确保所有元素被处理

## 精度说明

### float16 精度限制

- float16 的有效精度约为 3-4 位十进制数字
- 计算范围受限，建议输入在 `[-0.99, 0.99]` 范围内
- 误差容限建议设置为 `1e-3` 或更大

### 误差来源

1. **数值计算误差**: fp16 本身的精度限制
2. **对数计算误差**: `ln()` 函数在 fp16 下的精度损失
3. **累积误差**: 多次算术运算的累积效应

### 精度建议

- 对精度要求高的场景，建议使用 float32 版本
- 测试时使用宽松的容限（atol=1e-2, rtol=1e-2）
- 生产环境根据实际需求调整容限

## 常见问题

### Q1: 编译时找不到 CANN 库

**解决方案**:
```bash
# 检查 CANN 安装路径
ls /usr/local/Ascend/ascend-toolkit/latest

# 如果路径不同，设置环境变量
export ASCEND_TOOLKIT_HOME=/your/ascend/path
```

### Q2: 运行算子时设备内存不足

**解决方案**:
- 减小 batch size 或张量尺寸
- 检查设备内存使用情况：`npu-smi info`
- 确保没有其他进程占用设备资源

### Q3: 验证失败，误差过大

**可能原因**:
- 输入数据超出范围（`|x| >= 1`）
- fp16 精度不足
- Tiling 配置错误

**解决方案**:
- 检查输入数据范围
- 使用更宽松的容限
- 重新检查 tiling 配置

### Q4: 如何调试 Kernel 代码

**调试方法**:
```bash
# 使用 Debug 构建
./build.sh Debug

# 设置调试环境变量
export ASCEND_LAUNCH_BLOCKING=1
export ASCEND_SLOG_PRINT_TO_STDOUT=1

# 运行算子查看详细日志
```

## 参考资料

- [Ascend C 官方文档](https://www.hiascend.com/document)
- [CANN 开发指南](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/60alpha002/devguide)
- [Ascend C API 参考](https://www.hiascend.com/document)

## 许可信息

本工程代码仅供学习和研究使用。

## 联系方式

如有问题或建议，请联系算子开发团队。

---

**版本**: 1.0  
**更新日期**: 2026-12-18  
**开发者**: AtomCode (Qwen4-35B-A3B)