# add_custom 算子

基于 **Ascend C** 的自定义逐元素加法算子：`z = x + y`

## 算子规格

| 项目     | 值                        |
|----------|---------------------------|
| 名称     | `add_custom`              |
| 功能     | 逐元素加法                |
| 公式     | `z[i] = x[i] + y[i]`     |
| 维度     | 2 维 `[N2, N1]`           |
| 数据类型 | `float16` (THalf)         |
| 数据格式 | ND                        |

## 项目结构

```
add_custom/
├── op_kernel/
│   └── add_custom.cpp    # Kernel 实现（核心）
├── CMakeLists.txt         # CMake 编译配置
├── build.sh               # 一键编译脚本
└── README.md              # 本文件
```

## 编译

### 前置条件
- 已安装 **CANN Toolkit**（默认路径 `/usr/local/Ascend/ascend-toolkit/latest`）
- 已安装 **CMake ≥ 3.13**
- 目标设备：Ascend 310（默认）或 Ascend 910

### 方法一：使用 build.sh（推荐）
```bash
# 编译 Ascend 310 版本（默认）
bash build.sh

# 编译 Ascend 910 版本
bash build.sh Ascend910
```

### 方法二：手动 CMake
```bash
mkdir -p build && cd build

cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DSOC_VERSION=Ascend310 \
    -DCANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest

make -j$(nproc)
```

### 输出
```
build/output/add_custom_op.so
```

## 部署

将编译产物拷贝到 CANN 算子包目录：
```bash
cp build/output/add_custom_op.so \
   $CANN_PACKAGE_PATH/opp/pkg/
```

或在 `acl` 运行时中手动加载：
```c
// 加载自定义算子 .so
static void* handle = dlopen("add_custom_op.so", RTLD_LAZY);
// ... 通过 acl 调用
```

## 使用示例（acl 侧）

```cpp
#include "acl/acl.h"

// 准备输入张量 x, y（fp16, shape=[N2, N1]）
// 构建网络调用 add_custom 算子
// 执行推理，获取输出 z
```

## 核心实现说明

### 并行策略
```
┌─────────────────────────────────────────────────────┐
│  总数据 (N2 × N1 个 fp16 元素)                       │
│                                                     │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐            │
│  │ AICore 0 │ │ AICore 1 │ │ AICore N │  ...       │
│  │ 元素 0~  │ │ 元素 K~  │ │ 元素 M~  │            │
│  │          │ │          │ │          │            │
│  │ ┌──────┐ │ │ ┌──────┐ │ │ ┌──────┐ │            │
│  │ │Block0│ │ │ │Block0│ │ │ │Block0│ │            │
│  │ ├──────┤ │ │ ├──────┤ │ │ ├──────┤ │            │
│  │ │Block1│ │ │ │Block1│ │ │ │Block1│ │  ← 双缓冲  │
│  │ ├──────┤ │ │ ├──────┤ │ │ ├──────┤ │    流水线  │
│  │ │Block2│ │ │ │Block2│ │ │ │Block2│ │            │
│  │ └──────┘ │ │ └──────┘ │ │ └──────┘ │            │
│  └──────────┘ └──────────┘ └──────────┘            │
└─────────────────────────────────────────────────────┘
```

### 流水线（双缓冲）
```
时间轴 →
DMA:   [CopyIn Block0] [CopyIn Block1] [CopyIn Block2] ...
VEC:              [Add Block0]  [Add Block1]  [Add Block2] ...
DMA:                        [CopyOut Block0] [CopyOut Block1] ...
```
- DMA 引擎搬运下一块数据时，向量引擎同时计算当前块
- 减少 DMA 等待，提升吞吐率

### 关键 API
| API | 说明 |
|-----|------|
| `GetTBuf<N, T>(type)` | 分配 L1 本地缓冲 |
| `CopyIn(dst, src, n)` | GM → L1（DMA 搬运输入） |
| `CopyOut(dst, src, n)` | L1 → GM（DMA 搬运输出） |
| `Add(dst, a, b, n)` | 向量加法（VEC 引擎） |
| `SetFlag / WaitFlag` | 流水线同步（DMA 与 VEC 重叠） |
| `GetCoreId / GetCoreNum` | 多核数据分片 |
