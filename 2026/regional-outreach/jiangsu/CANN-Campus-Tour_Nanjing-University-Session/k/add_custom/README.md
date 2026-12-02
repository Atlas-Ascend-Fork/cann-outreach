# add_custom — Ascend C 自定义算子

对两个输入张量执行**逐元素加法**的 Ascend C 自定义算子。

## 算子定义

| 属性 | 值 |
|------|-----|
| 算子名称 | `add_custom` |
| 功能 | 逐元素加法 |
| 数学公式 | `z = x + y` |
| 输入 | `x`: `[N2, N1]` float16 ND；`y`: `[N2, N1]` float16 ND |
| 输出 | `z`: `[N2, N1]` float16 ND |
| 维度 | 2 维（ND 格式下最后一维 N1 连续，整体按一维字节流处理） |
| 数据类型 | float16 (half) |
| 数据格式 | ND |

## 项目结构

```
add_custom/
├── CMakeLists.txt                     # 顶层 CMake（定位 Ascend C SDK）
├── build.sh                           # 一键构建脚本
├── README.md
└── add_custom/
    ├── CMakeLists.txt                 # 算子库构建
    ├── inc/
    │   └── add_custom_tiling.h        # Tiling 数据结构 + host 端函数声明
    ├── src/
    │   ├── add_custom_tiling.cpp      # Tiling 计算（host 端）
    │   └── add_custom_kernel.cpp      # Kernel 实现（device 端，__aicore__）
    └── example/
        ├── CMakeLists.txt
        └── main.cpp                   # CPU 端测试（tiling 验证 + reference 验证）
```

## 设计说明

### 内存模型

- **GM（Global Memory）**：张量数据存放处，由 acl 分配，地址 256B 对齐。
- **UB（Unified Buffer）**：每个 AI Core 32 KB，用于 GM ↔ 计算单元的数据暂存。

### Tiling 策略

`AddTilingData` 以**字节**为单位划分迭代：

| 字段 | 含义 |
|------|------|
| `totalBytes` | 张量总字节数 = `N2 * N1 * sizeof(half)` |
| `blockBytes` | 每轮迭代处理的字节数（≤ 8 KB） |
| `blockNum` | 完整块数 = `totalBytes / blockBytes` |
| `remainBytes` | 尾块字节数 = `totalBytes % blockBytes` |

每个 tensor 每轮占用 8 KB UB，三个 tensor（x/y/z）共 24 KB < 32 KB UB 上限。

### Kernel 流程

```
for each full block:
    DataCopy(xUb, x + offset, blockBytes)   # GM → UB
    DataCopy(yUb, y + offset, blockBytes)   # GM → UB
    Add(zUb, xUb, yUb, elemCount)           # UB: z = x + y
    DataCopy(z + offset, zUb, blockBytes)   # UB → GM
if remainBytes > 0:
    ... same pipeline for tail ...
```

使用 Ascend C 向量指令 `Add` 完成逐元素加法，`DataCopy` 完成 GM ↔ UB 搬运（自动对齐处理）。

## 构建

### 前置条件

- 已安装 CANN / Ascend C 工具链（`ascend-toolkit`）
- CMake ≥ 3.13

### 编译

```bash
# 默认 SDK 路径 /usr/local/Ascend/ascend-toolkit/latest
./build.sh

# 或指定 SDK 路径
ASCEND_HOME=/path/to/ascend-toolkit/latest ./build.sh
```

产物：

- `build/add_custom/libadd_custom_kernel.so` — 算子 AOT 库
- `build/add_custom/example/add_custom_example` — 测试程序

### 运行测试

```bash
./build/add_custom/example/add_custom_example
```

测试内容（纯 CPU，不依赖 NPU）：

1. **Tiling 验证**：5 种规模（2 B ~ 1 MiB）下检查
   `blockNum * blockBytes + remainBytes == totalBytes` 等不变量；
2. **Reference 验证**：CPU 上计算 `z = x + y` 并与独立期望值比对（fp32 容差 1e-5）。

## NPU 端集成（示例）

在真实 NPU 上运行需补全 acl / Ascend C runtime 调用（见 `example/main.cpp` 中 `RunOnNpu()` 注释）：

```cpp
// 1. 设备/流初始化
// 2. aclrtMalloc 分配 x、y、z、tiling 的 GM 地址
// 3. AddCustomComputeTiling(&tiling, N2 * N1 * 2)   // 2 = sizeof(half)
// 4. aclrtMemcpy 将 x、y、tiling 拷入 GM
// 5. 启动 add_custom kernel（AOT .o 经 atc 编译，或用 runtime 自定义 launcher）
// 6. aclrtMemcpy 拷回 z
// 7. 校验
```

## 扩展方向

- **多核并行**：按 `N2` 行切分到多个 AI Core（当前为单核线性处理）；
- **非对齐尾块**：`remainBytes` 不是 `sizeof(half)` 整数倍时需 `DataCopyPad`；
- **dtype 扩展**：templize kernel 支持 float32 / bfloat16。
