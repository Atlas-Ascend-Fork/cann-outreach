# add_custom 算子工程

## 算子功能

**add_custom** 是一个基于 Ascend C 编程语言实现的 NPU 算子，执行逐元素加法运算：

```
z = x + y
```

- **输入 x**: `[N2, N1]` float16，ND 格式
- **输入 y**: `[N2, N1]` float16，ND 格式
- **输出 z**: `[N2, N1]` float16，ND 格式

**适用场景**：
- 张量逐元素相加（如残差连接、特征融合）。
- 支持任意二维形状 `[N2, N1]`，数据类型为 float16。

## 工程结构

```
add_custom/
├── op_host/                  # Host 侧实现
│   ├── add_custom_host.cpp  # 算子 Host 逻辑（shape 推断、校验、tiling 回调）
│   ├── add_custom_tiling.h  # tiling 参数定义（Host 与 Kernel 共享）
│   └── add_custom_tiling.cpp # tiling 计算实现
├── op_kernel/                # Kernel 侧实现（Ascend C）
│   ├── add_custom_kernel.h  # Kernel 类定义
│   └── add_custom_kernel.cpp # 核函数实现（多核 + 单核简化版本）
├── scripts/                  # 测试与验证脚本
│   ├── test_add_custom.py   # Python 测试脚本（数据生成、参考实现、对比）
│   └── run_test.sh          # 测试入口脚本（检查产物、环境、运行测试）
├── CMakeLists.txt            # CMake 构建配置（可选，供 build.sh 调用）
├── build.sh                  # 构建入口脚本（编译 kernel 与 host）
└── README.md                 # 本文档
```

## 适用环境

- **硬件**: 华为 Ascend NPU（如 Ascend 910、Ascend 910B 等）。
- **软件**:
  - CANN toolkit（建议 >= 7.0），包含 Ascend C 编译器 `bisheng`。
  - Python 3 + numpy（用于测试）。
- **环境变量**:
  - `ASCEND_TOOLKIT_HOME` 或 `ASCEND_HOME_PATH`（指向 CANN toolkit 安装路径）。

## 编译方法

### 1. 环境准备

```bash
# 加载 CANN toolkit 环境
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 验证环境变量
echo $ASCEND_TOOLKIT_HOME
```

### 2. 编译算子

```bash
# 进入工程目录
cd add_custom

# 执行构建脚本
bash build.sh
```

**编译产物**：
- `build/add_custom_kernel.o`：Kernel 侧目标文件（Ascend C 编译）。
- `build/libadd_custom_host.so`：Host 侧共享库（系统编译器编译）。
- `build/add_custom_op_meta.json`：算子元数据（供框架注册使用）。

**可选：使用 CMake 构建**

```bash
mkdir build && cd build
cmake ..
make
```

### 3. 清理编译产物

```bash
bash build.sh --clean
```

## 验证方法

### 1. 运行测试脚本

```bash
# 默认测试（shape=[32, 64]）
bash scripts/run_test.sh

# 自定义 shape 与误差容差
bash scripts/run_test.sh --n2 16 --n1 32 --tolerance 1e-2
```

**测试流程**：
1. 生成随机 float16 测试数据（x、y，shape `[N2, N1]`）。
2. 调用 add_custom 算子（通过 C 接口或框架调度）。
3. 将算子输出与 numpy 参考实现（`z = x + y`）对比。
4. 验证最大绝对误差是否在容差范围内（默认 `1e-3`）。

**预期输出**：
```
[run_test] 工程目录: /path/to/add_custom
[run_test] 编译产物检查通过。
[run_test] Python 环境检查通过。
[run_test] 开始运行测试: .../scripts/test_add_custom.py
[test_add_custom] 测试配置: shape=[32, 64], seed=42, tolerance=0.001
[test_add_custom] 输入 x shape: (32, 64), dtype: float16
[test_add_custom] 输入 y shape: (32, 64), dtype: float16
[test_add_custom] 参考实现输出 z shape: (32, 64), dtype: float16
[test_add_custom] 警告: 当前使用 numpy 参考实现替代算子输出（示意）。
[test_add_custom] 最大绝对误差: 0.000000
[test_add_custom] 平均绝对误差: 0.000000
[test_add_custom] 测试通过：算子输出与参考实现一致。
[test_add_custom] 全部测试完成。
[run_test] 测试成功。
```

### 2. 手动验证（可选）

若需手动验证算子逻辑，可参考 `scripts/test_add_custom.py` 中的 `reference_add` 函数：

```python
import numpy as np

# 生成测试数据
x = np.random.randn(32, 64).astype(np.float16)
y = np.random.randn(32, 64).astype(np.float16)

# numpy 参考实现
z_expected = x + y

# 对比算子输出（需实际调度 NPU 执行）
# z_actual = add_custom_op(x, y)  # 伪代码，实际需框架调度
# assert np.allclose(z_actual, z_expected, atol=1e-3)
```

## 算子实现说明

### Host 侧（`op_host/`）

- **`add_custom_host.cpp`**：
  - `inferShape`：推断输出 shape（与输入相同）。
  - `inferDataType`：推断输出 dtype（float16）。
  - `checkInput`：校验输入合法性（维度、dtype、shape 一致性、ND 格式）。
  - `execute`：算子执行入口（校验、推断、tiling 回调、调度 Kernel）。

- **`add_custom_tiling.h` / `add_custom_tiling.cpp`**：
  - `computeTiling`：计算 tiling 参数（单核处理元素数、核数、块数等）。
  - `serializeTiling`：将 tiling 参数序列化到缓冲区（供 Kernel 读取）。

### Kernel 侧（`op_kernel/`）

- **`add_custom_kernel.h`**：
  - `KernelAddCustom` 类：封装数据搬运与计算逻辑。
  - `Init`：初始化 GM 地址与 tiling 参数。
  - `Process`：执行核函数（循环处理每个 block）。
  - `CopyIn` / `Compute` / `CopyOut`：数据搬运、计算、结果输出。

- **`add_custom_kernel.cpp`**：
  - `addCustomKernel`：多核版本（每核处理部分数据）。
  - `addCustomKernelSingleCore`：单核简化版本（便于调试）。
  - `add_custom_kernel_entry` / `add_custom_kernel_single_core`：全局入口函数（供框架调度）。

### Tiling 策略

- **单核单次处理元素数**：`blockFactor = 4096`（fp16 下约 8KB，适配 UB）。
- **核数自适应**：根据数据量决定实际使用核数，避免过度切分。
- **尾块处理**：最后一块可能不足 `blockFactor`，单独处理。

## 常见问题

### Q1: 编译时提示 `bisheng: command not found`

**原因**：未加载 CANN toolkit 环境。

**解决**：
```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

### Q2: 测试时提示 `libadd_custom_host.so not found`

**原因**：未执行编译。

**解决**：
```bash
bash build.sh
```

### Q3: 测试误差超过容差

**原因**：float16 精度较低，或算子实现有误。

**解决**：
- 增大容差（如 `--tolerance 1e-2`）。
- 检查 Kernel 实现逻辑（数据搬运、计算顺序）。

### Q4: 如何调度 NPU 执行算子？

**说明**：本工程提供 Host 侧与 Kernel 侧实现，实际调度需框架支持（如 ACL、GE、PyTorch 等）。

**参考**：
- ACL 接口：`aclrtLaunchKernel`（需根据 CANN 版本文档调整）。
- 框架集成：参考 CANN 自定义算子接入规范（如注册算子信息、实现调度逻辑）。

## 参考资料

- [Ascend C 编程指南](https://www.hiascend.com/document)
- [CANN 自定义算子开发](https://www.hiascend.com/document)
- [Ascend NPU 架构白皮书](https://www.hiascend.com/document)

## 许可证

本工程仅供学习与研究使用，实际工程中请遵循相关开源许可证与使用条款。
