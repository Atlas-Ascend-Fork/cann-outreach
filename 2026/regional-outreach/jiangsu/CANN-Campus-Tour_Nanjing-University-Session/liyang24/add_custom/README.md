# add_custom 自定义算子（Ascend C）

基于昇腾 Ascend C 编程框架实现的自定义算子 `add_custom`：对两个输入张量 `x`、`y` 执行逐元素加法，输出结果张量 `z`。

## 1. 算子功能

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom` |
| 数学公式 | `z = x + y`（逐元素加法） |
| 输入 | `x`、`y`：2D 张量，shape 形如 `[N2, N1]`（如 `[8, 2048]`），数据类型 `float16`，数据格式 `ND` |
| 输出 | `z`：shape、数据类型、数据格式与输入 `x` 一致 |
| 实现框架 | Ascend C（AI Core 侧）+ CANN 自定义算子 Host 侧框架（OpDef 注册 + Tiling） |

数据流：

```text
x [N2, N1] (float16, ND) ─┐
                           ├─► add_custom (z = x + y) ─► z [N2, N1] (float16, ND)
y [N2, N1] (float16, ND) ─┘
```

## 2. 工程结构

```text
add_custom/
├── CMakeLists.txt           # 顶层构建配置（声明算子包、添加子目录）
├── build.sh                 # 构建入口脚本
├── README.md                # 本文档
├── op_host/                 # Host 侧实现
│   ├── CMakeLists.txt       # Host 侧构建配置（代码生成 + 编译 Host 库）
│   ├── add_custom.cpp       # 算子原型（OpDef）注册、Shape/数据类型推断、TilingFunc
│   └── add_custom_tiling.h  # Tiling 数据结构定义（Host / Kernel 共用）
├── op_kernel/               # Kernel（AI Core）侧实现
│   ├── CMakeLists.txt       # Kernel 侧构建配置
│   └── add_custom.cpp       # Ascend C 核函数实现（搬运 + 逐元素加法 + 写回）
└── scripts/                 # 辅助脚本与验证脚本
    ├── check_env.sh         # 构建前环境自检（CANN / CMake / NPU）
    └── verify_op.py         # NPU 功能验证脚本（aclnn 调用 + CPU 参考比对）
```

## 3. 适用环境

| 项目 | 要求 |
| --- | --- |
| 操作系统 | Linux（x86_64 / aarch64） |
| CANN | 提供 `find_package(ASC)` 与 `npu_op_*` CMake 接口的 8.x 版本（如 8.0.RC2 及以上） |
| AI 处理器 | 默认 `ascend910b`（Atlas A2 系列）；其他系列见下方说明 |
| 编译器 | CANN 配套的 GCC 工具链（Host 侧）与 Ascend C 编译器（Kernel 侧，由 CANN 提供） |
| CMake | >= 3.19 |
| NPU 设备 | 编译不需要；运行/验证需要可用 NPU（`npu-smi info` 可查） |

> 若目标 AI 处理器不是 `ascend910b`，请同步修改以下两处并保持一致：
> 1. `CMakeLists.txt` 中 `ASCEND_SOC_SERIES` 的默认值；
> 2. `op_host/add_custom.cpp` 中 `AddConfig("ascend910b")` 的取值。

## 4. 编译命令

```bash
# 1) 加载 CANN 环境（路径以实际安装为准）
source $ASCEND_HOME/set_env.bash

# 2)（可选）构建前环境自检
bash scripts/check_env.sh

# 3) 构建（build.sh 为构建入口）
cd add_custom
./build.sh
```

`build.sh` 内部等价于以下 CMake 命令：

```bash
cmake -S . -B build
cmake --build build --target binary package --parallel 8
```

构建成功后，`build/` 目录下生成 `.run` 格式的算子安装包，以及 Host 侧动态库、Kernel 二进制。

清理构建目录：

```bash
./build.sh clean
```

## 5. 数据规模约束

本示例的切分参数按固定配套关系设计（Block 内流水搬运）：

| 参数 | 位置 | 取值 | 含义 |
| --- | --- | --- | --- |
| `NUM_BLOCKS` | `op_host/add_custom.cpp` | 8 | 使用的 AI Core（Block）数量 |
| `TILE_NUM` | `op_host/add_custom.cpp` | 8 | 每个 Block 内总分块数量 |
| `BUFFER_NUM` | `op_kernel/add_custom.cpp` | 2 | 流水缓冲分组数 |
| `STATIC_TILE_LENGTH` | `op_kernel/add_custom.cpp` | 128 | 每个 Tile 的元素数（float16） |

约束关系：`总元素数 = NUM_BLOCKS × TILE_NUM × BUFFER_NUM × STATIC_TILE_LENGTH = 16384`。

因此本示例适配总元素数为 16384 的 2D 输入，例如：`[8, 2048]`、`[16, 1024]`、`[64, 256]`、`[128, 128]`、`[256, 64]` 等。

如需支持其他数据规模，请同步修改上述 4 个参数，使其乘积等于目标总元素数，且 `STATIC_TILE_LENGTH` 建议取 128 的整数倍（保证 UB 搬运 256 字节对齐）。

## 6. 验证方法

在装有昇腾 NPU 的环境中，按以下步骤验证：

```bash
# 0) 加载 CANN 环境
source $ASCEND_HOME/set_env.bash

# 1) 安装算子包（文件名以实际构建输出为准）
cd build
bash <算子包名>.run --prefix=$HOME/opp_add_custom
cd ..

# 2) 配置自定义算子包环境变量
export ASCEND_CUSTOM_OPP_PATH=$HOME/opp_add_custom

# 3) 运行验证脚本（NPU 上调用 aclnn 接口，与 CPU 参考结果比对）
python3 scripts/verify_op.py --shape 8 2048 \
    --op-api $HOME/opp_add_custom/lib64/libcust_opapi.so
```

验证通过时输出：

```text
[PASS] add_custom 验证通过: shape=(8, 2048), dtype=float16, z = x + y 与 CPU 参考完全一致
```

验证脚本说明（`scripts/verify_op.py`）：
- 生成随机整数数据（`[-100, 100]`）并转为 `float16`，避免舍入误差干扰比对；
- 通过 ctypes 直接调用算子包生成的 `aclnnAddCustomGetWorkspaceSize` / `aclnnAddCustom` 接口；
- 输出 `z` 取回 Host 后，与 numpy 参考结果 `z_ref = x + y` 逐元素严格比对（bit-exact）。

## 7. 文件清单

| 文件 | 说明 |
| --- | --- |
| `CMakeLists.txt` | 顶层构建配置：声明算子包、添加 `op_host`/`op_kernel` 子目录 |
| `build.sh` | 构建入口脚本（含 `clean` 子命令） |
| `README.md` | 本文档 |
| `op_host/CMakeLists.txt` | Host 侧构建配置：aclnn 代码生成、编译 Tiling 库与 aclnn 接口库 |
| `op_host/add_custom.cpp` | Host 侧实现：OpDef 算子原型注册、Shape/数据类型推断、TilingFunc |
| `op_host/add_custom_tiling.h` | Tiling 数据结构 `AddCustomTilingData` 定义（Host / Kernel 共用） |
| `op_kernel/CMakeLists.txt` | Kernel 侧构建配置：指定核函数源码并编译 Kernel 库 |
| `op_kernel/add_custom.cpp` | Ascend C 核函数实现：GM↔UB 搬运、逐元素加法、流水同步 |
| `scripts/check_env.sh` | 辅助脚本：构建前环境自检（CANN 环境 / CMake / NPU） |
| `scripts/verify_op.py` | 验证脚本：NPU 上经 aclnn 接口调用算子并与 CPU 参考结果比对 |
