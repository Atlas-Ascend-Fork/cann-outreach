# add_custom 自定义算子

基于 **Ascend C** 编程语言的自定义算子工程，实现两个输入张量的逐元素加法。

## 1. 算子功能

| 项目 | 说明 |
| ---- | ---- |
| 算子名称 | `add_custom` |
| 数学公式 | `z = x + y`（逐元素加法） |
| 输入 `x` | 张量，2 维 `[N2, N1]`，`float16`，ND 格式 |
| 输入 `y` | 张量，2 维 `[N2, N1]`，`float16`，ND 格式 |
| 输出 `z` | 张量，2 维 `[N2, N1]`，`float16`，ND 格式 |

- `x`、`y` 形状必须一致，输出 `z` 与 `x` 同形状、同数据类型。
- 计算在 AI Core 上并行：Host 侧 tiling 按核均分数据，Kernel 侧按 tile 逐块完成 `DataCopyIn → Add → DataCopyOut`。

## 2. 适用环境

| 项目 | 要求 |
| ---- | ---- |
| CANN 版本 | CANN 8.x（Ascend C 自定义算子开发框架） |
| 硬件 | Ascend NPU（示例以 910B 为例，可按需扩展 910 / 310P 等） |
| 工具链 | `ascend-toolkit`（路径取 `ASCEND_HOME_PATH` 或 `/usr/local/Ascend/ascend-toolkit/latest`） |
| 构建工具 | CMake ≥ 3.13，支持 C++14 的编译器（gcc / g++） |
| 验证依赖 | Python 3 + `numpy`（CPU 侧验证，必需）；`torch` + `torch_npu`（NPU 功能验证，可选） |

> 注：不同 CANN 小版本的头文件与 API 签名略有差异，请以实际安装的
> `ascend-toolkit` 为准；本工程按 CANN 8.x 通用写法实现。

## 3. 工程结构

```
add_custom/
├── CMakeLists.txt          # 根构建配置：定位 CANN 工具链、挂载 op_host
├── build.sh                # 构建入口：Host .so + Kernel .o
├── README.md               # 本文档
├── op_host/                # Host 侧实现与 tiling
│   ├── CMakeLists.txt      # Host 侧 .so 构建配置
│   ├── add_custom.cpp      # 算子原型（Shape/DataType 推导）+ tiling 计算 + 注册
│   └── add_custom_tiling.h # Tiling 数据结构（Host / Kernel 共用定义）
├── op_kernel/              # Kernel 侧实现（Ascend C）
│   └── add_custom.cpp      # 算子入口：逐元素加法（float16）
└── scripts/                # 辅助脚本与测试/验证脚本
    ├── check_env.sh        # 检查 CANN 环境、NPU 设备、构建产物
    └── run_test.py         # 功能验证（tiling 逻辑 + CPU 参考 + 可选 NPU）
```

## 4. 编译命令

> 本任务仅交付工程文件，无需实际编译；以下命令供在有 CANN 环境的机器上构建时使用。

```bash
# 进入工程根目录
cd add_custom

# （可选）检查环境
bash scripts/check_env.sh

# 完整构建（Host .so + Kernel .o）
bash build.sh

# 清理后重新构建
bash build.sh clean
```

构建产物输出到工程根下的 `output/`：

```
output/
├── libadd_custom_host.so   # Host 侧动态库（算子原型 + tiling）
└── add_custom.o            # Kernel 侧目标文件（按架构各一份）
```

### Kernel 编译命令示例

`build.sh` 中调用 CANN 编译器（`atc` / `ccec`）编译 Kernel，示例命令如下
（架构与编译器路径以实际工具链为准）：

```bash
# 以 910B 为例
atc --soc_version=Ascend910B \
    -I "${ASCEND_HOME_PATH}/include" \
    op_kernel/add_custom.cpp \
    -o output/add_custom.o
```

## 5. 验证方法

验证脚本统一放在 `scripts/`，分三层，逐层可选：

```bash
# 1) 环境检查
bash scripts/check_env.sh

# 2) 功能验证（CPU 侧始终执行；NPU 侧视环境自动跳过）
python3 scripts/run_test.py
```

`run_test.py` 的验证内容：

| 层级 | 内容 | 依赖 | 说明 |
| ---- | ---- | ---- | ---- |
| ① Tiling 逻辑验证 | 仿真 AI Core 均分 + tile 切分，断言覆盖**完整、无重复、不越界** | 仅 Python/numpy | 无 NPU 也可运行，用于验证切分正确性 |
| ② CPU 参考计算 | 构造 `x`、`y`（float16），计算 `z = x + y` 作为参考 | 仅 Python/numpy | 给出参考结果 |
| ③ NPU 功能验证 | 在 NPU 上运行 `add_custom` 并与 CPU 参考对比（`allclose`，rtol/atol=1e-2） | `torch` + `torch_npu` + 已构建/注册的算子 | 环境不满足时自动跳过并打印步骤 |

NPU 侧验证的典型流程（需算子已构建并注册进框架）：

```python
import numpy as np
import torch
import torch_npu  # noqa: F401

x = (np.random.randn(256, 256) * 0.1).astype(np.float16)
y = (np.random.randn(256, 256) * 0.1).astype(np.float16)
z_ref = (x + y).astype(np.float16)

x_npu = torch.from_numpy(x).half().npu()
y_npu = torch.from_numpy(y).half().npu()
z_npu = torch.ops.add_custom(x_npu, y_npu)      # 算子名 add_custom

assert np.allclose(z_npu.cpu().numpy(), z_ref, rtol=1e-2, atol=1e-2)
print("NPU add_custom 验证通过")
```

## 6. 备注

- 本工程仅包含算子工程文件，不含 `.git/`、缓存、编译产物或日志。
- 交付目录未在仓库内执行 `git init`。
- Tiling 结构在 `op_host/add_custom_tiling.h` 与 `op_kernel/add_custom.cpp` 中重复定义，
  修改时请保持两侧严格一致。
