# add_custom 算子工程

## 算子功能

`add_custom` 是一个基于 Ascend C 编程语言实现的自定义算子，对两个输入张量 `x` 和 `y` 执行逐元素加法运算，返回结果张量 `z`。

### 数学公式

```
z = x + y
```

### 输入输出规格

| 张量 | 角色 | 维度 | 数据类型 | 数据格式 |
|------|------|------|----------|----------|
| x | 输入 | 2 维 `[N2, N1]` | float16 | ND |
| y | 输入 | 2 维 `[N2, N1]` | float16 | ND |
| z | 输出 | 2 维 `[N2, N1]` | float16 | ND |

**约束**：
- x、y、z 的 Shape 必须完全一致
- 支持任意 2 维形状，例如 `[4, 128]`、`[1024, 4096]` 等
- 空张量（元素数为 0）直接返回，不执行计算

## 适用环境

### 硬件环境
- 华为昇腾（Ascend）系列 AI 处理器
  - Ascend 910B（推荐）
  - Ascend 310（需调整编译参数）

### 软件环境
- CANN Toolkit 8.0 或以上版本
- Python 3.8+（用于验证脚本）
- g++ 7.3+（支持 C++17）
- CMake 3.16+（可选，用于 IDE 配置）

### 环境变量配置
```bash
# 在 ~/.bashrc 或终端中设置
export ASCEND_HOME=/usr/local/Ascend/ascend-toolkit/latest
export ASCEND_TOOLKIT_HOME=${ASCEND_HOME}
export ASCEND_CPP_HOME=${ASCEND_HOME}/aarch64-linux/ascendc
export PATH=${ASCEND_CPP_HOME}/bin:${PATH}
export LD_LIBRARY_PATH=${ASCEND_HOME}/aarch64-linux/lib64:${LD_LIBRARY_PATH}
```

## 编译命令

### 一键编译

```bash
cd add_custom
bash build.sh
```

编译产物位于 `build/out/` 目录：
- `libadd_custom.so`：算子动态链接库
- `add_custom.o`：Kernel 侧目标文件
- `add_custom_host.o`：Host 侧目标文件

### 手动编译（可选）

#### 编译 Kernel 侧
```bash
${ASCEND_CPP_HOME}/bin/ascendc \
    -c op_kernel/add_custom.cpp \
    -o build/out/add_custom.o \
    -I op_kernel \
    -I ${ASCEND_CPP_HOME}/include \
    --npu-arch=ascend910b
```

#### 编译 Host 侧
```bash
g++ -std=c++17 -c op_host/add_custom.cpp \
    -o build/out/add_custom_host.o \
    -I op_host \
    -I ${ASCEND_HOME}/aarch64-linux/include \
    -I ${ASCEND_CPP_HOME}/include
```

#### 链接生成动态库
```bash
g++ -shared -o build/out/libadd_custom.so \
    build/out/add_custom_host.o \
    -L${ASCEND_HOME}/aarch64-linux/lib64 \
    -lascendcl
```

## 验证方法

### 1. Shape 与数据类型检查

运行约束检查脚本，验证算子的 Shape、数据类型和 tiling 参数计算逻辑：

```bash
python3 scripts/shape_check.py
```

预期输出：
```
============================================================
add_custom 算子约束检查
============================================================
[INFO] add_custom Shape 约束:
  input_x: rank=2, dtype=float16, format=ND
  input_y: rank=2, dtype=float16, format=ND
  output_z: rank=2, dtype=float16, format=ND

[INFO] 一致性约束:
  - x.shape == y.shape == z.shape
  - x.dim(0) == y.dim(0) == z.dim(0)
  - x.dim(1) == y.dim(1) == z.dim(1)

[INFO] Tiling 参数验证 (calcLength=16384):
  [PASS] Shape [4, 128]: total=512, repeat=1
  [PASS] Shape [1024, 4096]: total=4194304, repeat=256
  [PASS] Shape [8192, 8192]: total=67108864, repeat=4096

============================================================
[PASS] 所有约束检查通过
============================================================
```

### 2. NPU 运行时验证

在 NPU 环境中执行实际算子验证：

```bash
# 使用默认形状 [4, 128]
python3 scripts/verify_add_custom.py

# 指定形状和设备
python3 scripts/verify_add_custom.py --shape 1024 4096 --device 0
```

验证脚本会：
1. 生成随机 fp16 输入张量
2. 使用 NumPy 计算参考结果 `z_ref = x + y`
3. 在 NPU 上执行自定义算子得到 `z_npu`
4. 比对 `z_npu` 与 `z_ref`，计算误差

### 3. MindSpore 集成测试（可选）

将算子安装到 MindSpore 后，可在图模式下使用：

```python
import mindspore as ms
from mindspore import Tensor, ops
import numpy as np

# 加载自定义算子
ms.load_custom_op("build/out/libadd_custom.so")

# 构造测试数据
x_np = np.random.randn(4, 128).astype(np.float16)
y_np = np.random.randn(4, 128).astype(np.float16)

x = Tensor(x_np)
y = Tensor(y_np)

# 执行自定义算子
z = ops.add_custom(x, y)

# 验证结果
ref = Tensor(x_np + y_np)
assert np.allclose(z.asnumpy(), ref.asnumpy(), atol=1e-3)
```

## 工程目录结构

```
add_custom/
├── op_kernel/              # Kernel 侧实现（AI Core 上运行）
│   ├── add_custom.h        # 算子类定义（模板实现）
│   └── add_custom.cpp     # 核函数入口与 tiling 定义
├── op_host/                 # Host 侧实现（CPU 上运行）
│   ├── add_custom_tiling.h # tiling 数据结构定义
│   └── add_custom.cpp     # 算子注册与 tiling 计算
├── scripts/                 # 辅助脚本与验证工具
│   ├── shape_check.py     # Shape 与约束检查脚本
│   └── verify_add_custom.py # NPU 运行时验证脚本
├── build.sh                 # 构建入口脚本
├── CMakeLists.txt           # CMake 配置文件（IDE 索引用）
└── README.md                 # 本文档
```

## 技术实现要点

### Kernel 侧实现
- 使用 Ascend C 的 `TQue`、`TBuf` 管理片上缓存
- 采用 `DataCopy` 进行 GM ↔ UB 数据搬运
- 使用 `Add<T>` 模板函数执行向量加法
- 通过分块处理（repeat 机制）支持任意大小的输入

### Host 侧实现
- 使用 `BEGIN_TILING_DATA_DEF` 定义 tiling 数据结构
- 通过 `TilingFunc` 计算分块参数（totalElementNum、repeatTimes、calcLength）
- 使用 `REG_OP` 注册算子接口定义
- `SetBlockDim` 设置 AI Core 并行度

### 数据类型与格式
- 输入输出均为 float16（半精度浮点）
- ND 格式表示数据按行优先（row-major）连续存储
- 2 维张量在内部展平为一维元素流处理

## 注意事项

1. **编译环境**：必须在 Linux aarch64 环境下编译（Ascend 处理器架构）
2. **算子安装**：编译产物需安装到 CANN 算子包目录才能在 MindSpore 中使用
3. **数值精度**：fp16 计算存在精度损失，验证时需设置合理的容差（建议 `atol=1e-3`）
4. **设备选择**：通过 `--device` 参数指定 NPU 设备编号（0-7，取决于硬件配置）
5. **形状约束**：当前实现仅支持 2 维输入，如需支持更高维度需修改 tiling 逻辑

## 许可证

本项目仅供学习和研究使用。

## 参考资料

- [Ascend C 编程指南](https://www.hiascend.com/document)
- [CANN 自定义算子开发](https://www.hiascend.com/developer/downloadCommunity)
- [MindSpore 自定义算子集成](https://www.mindspore.cn/docs)