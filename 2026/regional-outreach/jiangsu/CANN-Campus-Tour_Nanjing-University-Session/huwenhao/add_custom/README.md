# add_custom 算子工程

基于 Ascend C 编程语言实现的逐元素加法算子，对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`。

## 算子功能

数学公式：

\[
z = x + y
\]

其中 `x`、`y`、`z` 均为张量。

### 约束

| 项目 | 约束 |
| --- | --- |
| Shape | 2 维，如 `[N2, N1]` |
| 数据类型 | float16 |
| 数据格式 | ND |
| 输入 | `x`、`y`，要求同形、同 dtype、同 format |
| 输出 | `z`，与输入同形、同 dtype、同 format |

### 实现说明

- **Kernel 侧**（`op_kernel/`）：使用 Ascend C 的 `TPipe` / `TQue` / `GlobalTensor` / `LocalTensor` 接口，按 tile 将数据从 GM 搬运到 UB，调用 `Add` 完成逐元素加法后搬回 GM。
- **Host 侧**（`op_host/`）：负责算子注册、`InferShape` / `InferDtype` / `InferFormat` 推导、Tiling 计算（`totalLength = N2 * N1`，`tileLength` 受 UB 单次搬运上限约束）以及 Kernel 参数组装与下发。
- **ND 格式**：`x` / `y` / `z` 在 GM 上均为连续内存，2 维 `[N2, N1]` 可直接展平为一维序列处理。

## 适用环境

| 项目 | 要求 |
| --- | --- |
| 硬件 | 昇腾 AI 处理器（Ascend NPU），如 Ascend310B / Ascend910B 等 |
| 软件 | CANN Toolkit（Ascend CL），建议 6.0 及以上版本 |
| 编译器 | CANN 自带的 Ascend C Kernel 编译器（bisheng / cce） |
| 操作系统 | Linux x86_64 或 Linux aarch64（以 CANN 官方支持列表为准） |
| Python | 3.7 及以上（用于验证脚本），需安装 `numpy` |
| 默认 SoC | `Ascend310B`（可通过 `--soc` 参数覆盖） |
| 默认 Toolkit 路径 | `/usr/local/Ascend/ascend-toolkit/latest`（可通过 `--toolkit` 参数覆盖） |

## 目录结构

```
add_custom/
├── build.sh                  # 构建入口脚本
├── CMakeLists.txt             # CMake 构建配置
├── README.md                  # 本文件
├── op_host/                   # Host 侧实现
│   ├── add_custom.cpp         # 算子注册、推导、Tiling、Kernel 下发
│   ├── add_custom_tiling.h    # Tiling 参数定义
│   └── add_custom_tiling.cpp  # Tiling 计算实现
├── op_kernel/                 # Kernel 侧实现
│   ├── add_custom_kernel.h    # Kernel 模板类与常量定义
│   └── add_custom_kernel.cpp  # Ascend C Kernel 实现与入口
└── scripts/                   # 辅助脚本
    ├── build_op.sh             # Kernel 侧编译辅助脚本
    └── verify_add_custom.py    # 算子正确性验证脚本
```

## 编译命令

### 一键构建

```bash
bash build.sh --soc Ascend310B --toolkit /usr/local/Ascend/ascend-toolkit/latest
```

构建流程依次执行：

1. **Host 侧编译**：通过 `CMakeLists.txt` 配置，调用 `cmake` + `make` 生成 `build/libadd_custom_host.so`。
2. **Kernel 侧编译**：调用 `scripts/build_op.sh`，使用 Ascend C Kernel 编译器编译 `op_kernel/add_custom_kernel.cpp`，生成 `output/kernel/add_custom_kernel.o`。
3. **算子包打包**：将 Host 库与 Kernel 目标文件复制到 `output/add_custom_package/`，并生成 `op_info.json` 元信息文件。

### 仅编译 Kernel 侧

```bash
bash scripts/build_op.sh --soc Ascend310B --toolkit /usr/local/Ascend/ascend-toolkit/latest
```

### 清理构建产物

```bash
bash build.sh --clean
```

### 常用参数

| 参数 | 说明 | 默认值 |
| --- | --- | --- |
| `--soc <SOC_VERSION>` | 目标 SoC 版本 | `Ascend310B` |
| `--toolkit <ASCEND_TOOLKIT_HOME>` | CANN Toolkit 安装路径 | `/usr/local/Ascend/ascend-toolkit/latest` |
| `--clean` | 构建前清理 `build/` 与 `output/` 目录 | 否 |

## 验证方法

### 正确性验证

使用 `scripts/verify_add_custom.py` 验证算子输出正确性：

```bash
python3 scripts/verify_add_custom.py --shape 32 64 --iters 1
```

验证流程：

1. 生成随机 float16 输入张量 `x` / `y`（Shape 为 `[N2, N1]`，取值范围 `[-10, 10]`）。
2. 调用 `add_custom` 算子计算 `z = x + y`。
3. 与 numpy 参考结果对比，使用 `atol=1e-3`、`rtol=1e-3` 容差判断是否通过。

### 验证脚本参数

| 参数 | 说明 | 默认值 |
| --- | --- | --- |
| `--shape N2 N1` | 输入形状 `[N2, N1]` | `32 64` |
| `--dtype` | 数据类型，当前仅支持 `float16` | `float16` |
| `--iters N` | 迭代次数（用于性能测试） | `1` |

### 模拟模式

若运行环境未安装 CANN Python 接口（`acl` / `npu`），验证脚本会自动进入 numpy 模拟模式，仅验证算法逻辑正确性，不执行真实 NPU 计算。

### 预期输出

```
=== add_custom verification ===
Shape: [32, 64]
Iterations: 1
Input x shape: (32, 64), dtype: float16
Input y shape: (32, 64), dtype: float16
Reference z shape: (32, 64), dtype: float16
Running on NPU ...
  Iteration 1/1 completed
PASS: Output matches reference within tolerance (atol=1e-3)
```

## 注意事项

1. **编译器可用性**：`scripts/build_op.sh` 会检测 `bisheng` 编译器是否存在；若不存在则生成占位 `.o` 文件以便构建流程继续（仅用于演示，非真实编译）。实际部署前请确保 CANN Toolkit 已正确安装。
2. **Host 侧链接库**：`CMakeLists.txt` 中链接的 `libascendcl.so` 为示例库名，请根据实际 CANN 版本调整。
3. **Kernel 入口签名**：`op_kernel/add_custom_kernel.cpp` 中的 `extern "C" __global__ __aicore__ void add_custom(...)` 为 Ascend C 标准 Kernel 入口签名，`workspace` 与 `tiling` 参数按占位处理。
4. **Shape 约束**：本算子仅支持 2 维输入，`InferShape` 与 `TilingFunc` 中均包含维度数校验。
5. **dtype 约束**：仅支持 float16，`InferDtype` 中包含 dtype 校验。
6. **format 约束**：仅支持 ND，`InferFormat` 中包含 format 校验。
7. **空输入**：`TilingFunc` 要求输入非空（`N2 > 0` 且 `N1 > 0`），空输入会返回失败。

## 许可

本工程仅用于演示 Ascend C 算子开发流程，实际部署请遵循 CANN 官方许可与支持范围。