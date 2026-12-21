# GCD123 算子工程

## 算子功能

gcd123 算子用于计算两个输入张量的最大公约数（Greatest Common Divisor）。

- **输入参数**：
  - `self`: 第一个输入张量
  - `other`: 第二个输入张量
- **输出参数**：
  - `out`: 最大公约数结果张量
- **Shape 支持**：4维，如 [N4, N3, N2, N1]
- **Broadcast 规则**：`self` 和 `other` 需满足 Broadcast 关系，输出 Shape 与 Broadcast 后的 Shape 一致
- **数据类型**：float16
- **数据格式**：ND

## 适用环境

- Ascend C 框架
- CANN Toolkit
- 支持的硬件：Ascend 910/310 系列

## 工程目录结构

```
gcd123/
├── op_host/          # Host 侧实现和 tiling 文件
├── op_kernel/        # Kernel 侧实现
├── scripts/          # 辅助脚本及测试脚本
├── build.sh          # 构建入口脚本
├── CMakeLists.txt    # CMake 构建配置
└── README.md         # 说明文档
```

## 编译命令

```bash
cd gcd123
./build.sh
```

## 验证方法

编译完成后，运行测试脚本：

```bash
cd gcd123/scripts
python test_gcd123.py
```

测试脚本会验证算子的正确性，包括基本功能测试和 Broadcast 场景测试。