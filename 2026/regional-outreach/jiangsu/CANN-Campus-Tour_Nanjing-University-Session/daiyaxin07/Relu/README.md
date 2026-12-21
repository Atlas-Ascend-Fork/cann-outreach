# AscendC Relu 算子

## 算子功能

Relu 算子实现线性整流函数（Rectified Linear Unit），对输入张量的每个元素应用 Relu 激活函数：

```
Relu(x) = max(0, x)
```

- **输入**: 1 个输入张量，形状为 4 维 [N4, N3, N2, N1]，数据类型为 float16，数据格式为 ND
- **输出**: 1 个输出张量，形状与输入相同，数据类型为 float16

## 适用环境

- CANN (Compute Architecture for Neural Networks) 工具包
- AscendC 框架
- 支持 Ascend NPU 设备

## 目录结构

```
.
├── op_host/          # Host 侧实现
│   ├── op_api/       # 算子 API 层
│   └── op_kernel/   # Kernel 头文件
├── op_kernel/        # Kernel 侧实现
├── scripts/          # 辅助脚本及测试验证脚本
├── build.sh         # 构建入口脚本
├── CMakeLists.txt    # CMake 构建配置
└── README.md        # 本文档
```

## 编译命令

### 1. 设置 CANN 环境

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

### 2. 编译算子

```bash
chmod +x build.sh
./build.sh
```

或者手动编译：

```bash
mkdir -p build && cd build
cmake ..
cmake --build . -j$(nproc)
```

### 3. 编译结果

编译产物位于 `build/lib/` 和 `build/kernel/` 目录。

## 验证方法

运行测试脚本验证算子功能：

```bash
cd scripts
python test_relu.py
```

测试脚本会：
1. 生成随机输入数据
2. 调用 Relu 算子进行计算
3. 与参考实现对比结果
4. 输出验证结果

## 依赖

- CANN 工具包（建议版本 7.0 及以上）
- CMake 3.16 或更高版本
- Python 3.7+（用于测试）
- Ascend NPU 设备