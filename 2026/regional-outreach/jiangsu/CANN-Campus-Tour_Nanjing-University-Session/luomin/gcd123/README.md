# gcd123 算子工程

## 算子功能

**gcd123** 是一个基于 Ascend C 框架开发的自定义算子，用于计算两个输入张量的逐元素最大公约数（Greatest Common Divisor, GCD），支持广播机制。

### 功能描述

- **输入**: 两个 float16 张量 `self` 和 `other`
  - Shape: 4 维 `[N4, N3, N2, N1]`
  - 两个输入的 Shape 需满足 Broadcast（广播）关系
- **输出**: 一个 float16 张量 `out`
  - Shape: 与 `self` 和 `other` 广播后的 Shape 一致
  - 数据类型: float16
  - 数据格式: ND

### 算法

采用 **Euclidean 算法**（辗转相除法）计算最大公约数：
1. 若两数中有一个为 0，则 GCD 为另一个数
2. 否则，用较大数除以较小数取余，重复此过程直到余数为 0
3. 最后的除数即为最大公约数

### 广播规则

- 两个 Shape 从右向左逐维度对齐
- 若某维度相等，或其中一方为 1，则该维度可广播
- 广播后该维度取两方最大值

### 示例

```
self shape:  [2, 3, 4, 5]
other shape: [1, 3, 1, 5]  (可广播)
out shape:   [2, 3, 4, 5]  (广播后)
```

## 适用环境

- **硬件平台**: 华为昇腾 AI 处理器（Ascend NPU）
- **软件框架**: Ascend C（CANN）
- **CANN 版本**: 建议 7.0 及以上版本
- **操作系统**: Linux (aarch64 或 x86_64)

### 依赖

- CANN Ascend-toolkit（包含编译器、运行时库）
- cmake >= 3.16
- make 或 ninja
- Python 3.x（用于验证脚本）
- NumPy（用于验证脚本）

## 目录结构

```
gcd123/
├── build.sh                 # 构建入口脚本
├── CMakeLists.txt         # 顶层构建配置
├── README.md              # 本文档
├── op_host/                # Host 侧实现
│   ├── CMakeLists.txt
│   ├── gcd123_host.cpp     # Host 侧主实现（算子注册、tiling、InferShape）
│   └── gcd123_tiling.h     # Tiling 参数定义与广播计算
├── op_kernel/             # Kernel 侧实现
│   ├── CMakeLists.txt
│   ├── gcd123_kernel.cpp   # Kernel 侧主实现（GCD 算法、广播逻辑）
│   └── gcd123_kernel.h     # Kernel 侧头文件
└── scripts/               # 辅助脚本
    ├── verify_gcd123.py    # 算子功能验证脚本（CPU 参考实现）
    └── generate_onnx_gcd123.py  # ONNX 模型生成脚本
```

## 编译命令

### 1. 设置环境变量

首先确保已安装 CANN Ascend-toolkit 并设置环境变量：

```bash
# 若已安装到默认路径
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 或手动设置
export ASCEND_HOME_PATH=/path/to/ascend-toolkit
```

### 2. 使用构建脚本（推荐）

```bash
cd gcd123
bash build.sh
```

默认会在当前目录下创建 `build/` 目录，编译产物位于该目录中。

### 3. 手动编译

```bash
cd gcd123
mkdir -p build && cd build

# 配置 CMake（指定 CANN 路径）
cmake .. -DCANN_PATH=$ASCEND_HOME_PATH

# 编译 Kernel 和 Host 侧
make gcd123_kernel gcd123_host -j4
```

### 4. 编译产物

- `libgcd123_kernel.so` —— Kernel 侧动态库（供 aclnn/op graph 加载执行）
- `libgcd123_host.so` —— Host 侧动态库（提供算子信息、tiling、InferShape）

## 验证方法

### 1. 功能验证（CPU 参考实现）

使用 `scripts/verify_gcd123.py` 在 CPU 上验证 GCD 算法逻辑与广播规则：

```bash
cd gcd123/scripts
python3 verify_gcd123.py
```

该脚本会：
- 生成随机 float16 输入张量
- 使用 NumPy 计算参考 GCD 结果
- 验证广播后的输出 shape 正确性
- 抽样检查 GCD 算法正确性

### 2. ONNX 模型生成（可选）

若需测试算子与 ONNX 运行时的兼容性，可生成包含 gcd123 算子的 ONNX 模型：

```bash
cd gcd123/scripts
python3 generate_onnx_gcd123.py --output gcd123_model.onnx
```

注意：gcd123 为自定义算子，需在 ONNX 自定义域中实现。

### 3. NPU 上验证（需编译算子）

若需在昇腾 NPU 上验证算子实际执行结果：

1. **编译算子**: 执行 `bash build.sh`
2. **集成到应用**: 通过 aclnn 或昇腾 AI 框架调用算子
3. **对比结果**: 将 NPU 输出与 `verify_gcd123.py` 的参考结果对比

### 4. 测试用例示例

验证脚本包含以下测试用例：
- 相同 shape 输入
- 单维度广播（维度 1、2、3、4）
- 多维广播
- 小 shape 与大 shape

## 注意事项

1. **数据类型**: 本算子输入输出均为 float16，GCD 算法内部会先将 float16 转为整数计算
2. **广播限制**: 两个输入的 Shape 必须满足广播规则，否则 tiling 会失败
3. **维度限制**: 仅支持 4 维输入，若需更高维度需扩展 tiling 逻辑
4. **编译环境**: 需使用 CANN 自带编译器（clang）编译 Kernel 侧代码，系统编译器可能无法编译 Ascend C 模板代码

## 常见问题

### Q: 编译时提示找不到 `akkernel_kernel.h`

A: 请检查 `CANN_PATH` 或 `ASCEND_HOME_PATH` 是否正确指向 Ascend-toolkit 安装目录，确保 `include/` 子目录存在该头文件。

### Q: Kernel 侧编译失败，提示语法错误

A: Kernel 侧代码使用 Ascend C 模板，需使用 CANN 自带 clang 编译。若系统编译器无法编译，请安装完整 Ascend-toolkit 或使用 `opgen`/`opbuild` 工具链。

### Q: 如何在 Python 中调用算子？

A: 需通过 aclnn 或昇腾 AI 框架（如 MindSpore、PyTorch Ascend）集成算子。具体方法请参考 CANN 官方文档。

## 参考文档

- [CANN 官方文档](https://www.hiascend.com/document)
- [Ascend C 编程指南](https://www.hiascend.com/document)
- [自定义算子开发教程](https://www.hiascend.com/document)

## 许可证

本项目仅供学习与研究使用，遵循相关开源许可证。

## 联系方式

如有问题或建议，请联系算子开发者或提交 Issue。
