# add_custom 算子（AscendC 自定义算子工程）

## 1. 算子功能

`add_custom` 是一个逐元素加法算子，数学公式为：

```
z = x + y
```

| 项目 | 说明 |
| --- | --- |
| 算子类型（OpType） | `AddCustom`（核函数入口名 `add_custom`） |
| 输入 | `x`、`y`：2 维张量，shape 形如 `[N2, N1]` |
| 输出 | `z`：与 `x` 同 shape、同 dtype |
| 数据类型 | float16（`DT_FLOAT16`，即 `half`） |
| 数据格式 | ND |
| 计算方式 | 向量化：Kernel 侧使用 AscendC 向量指令 `Add` 批量计算，无标量逐元素循环 |

## 2. 适用环境

- **硬件**：昇腾 AI 处理器（默认按 `ascend910b` 配置；更换芯片见下文"更换目标芯片"）。
- **软件**：已安装并加载对应版本的 CANN 软件包，且 `CANN_HOME` 已设置，例如：

  ```bash
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  ```

- **工具**：`cmake >= 3.19`（`find_package(ASC)` 依赖 CANN 软件包提供的 CMake modules）。

> 本算子为纯向量（Vector）算子，不涉及 Cube 矩阵计算。

## 3. 目录结构

工程根目录仅包含以下六项：

```
add_custom/
├── CMakeLists.txt            # 顶层构建配置：声明算子包、加载 op_host / op_kernel
├── build.sh                  # 构建入口脚本
├── README.md                 # 本文档
├── op_host/                  # Host 侧实现
│   ├── CMakeLists.txt        #   Host 侧构建（代码生成 + 编译 aclnn/原型/tiling 库）
│   └── add_custom.cpp        #   算子原型注册(OpDef) + InferShape/InferDataType + TilingFunc
├── op_kernel/                # 核函数（Kernel）侧实现
│   ├── CMakeLists.txt        #   Kernel 侧构建（npu_op_kernel_*）
│   ├── add_custom.cpp        #   核函数入口与核心实现（多核切分 + 双缓冲 + 向量 Add）
│   └── add_custom_tiling.h   #   Host/Kernel 共享的 TilingData 结构体
└── scripts/                  # 辅助 / 测试 / 验证脚本
    ├── check_env.sh          #   CANN 环境与 NPU 设备检查
    ├── test_aclnn_add_custom.cpp  # aclnn 单算子调用验证程序
    └── run_test.sh           #   编译并运行验证程序
```

## 4. 编译命令

在工程根目录（`add_custom/`）下执行：

```bash
# 1) 加载 CANN 环境（按实际安装路径）
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 2) 一键构建（默认目标 ascend910b）
./build.sh

# 2') 或指定目标芯片系列
./build.sh ascend910b
```

`build.sh` 等价于：

```bash
cmake -S . -B build -DASCEND_SOC_SERIES=ascend910b -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

构建产物（算子 run 包、aclnn 接口头/库、kernel 库等）输出到 `build/` 目录。

**手工分步构建**（与 `build.sh` 等价）：

```bash
cmake -S . -B build -DASCEND_SOC_SERIES=ascend910b -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

### 更换目标芯片

需同时修改两处，且保持一致：

1. `build.sh` 的默认参数（或调用参数），例如 `./build.sh ascend310p`；
2. `op_host/add_custom.cpp` 中 `AICore().AddConfig("<series>")` 的字符串。

## 5. 验证方法

验证脚本统一位于 `scripts/`，不单独建立 `test/` 或 `tests/` 目录。

### 5.1 环境检查

```bash
./scripts/check_env.sh
```

检查 `CANN_HOME`、CANN 版本、`ascend-toolkit` 关键目录与 NPU 设备（`npu-smi info`）。

### 5.2 功能验证（aclnn 单算子调用）

前置：先执行 `./build.sh` 生成算子包（含 aclnn 接口头 `aclnn_add_custom.h` 与 `libcust_opapi.so` 等库）。

```bash
# 默认 shape [4, 512]
./scripts/run_test.sh

# 或指定 2 维 shape [N2, N1]
./scripts/run_test.sh 8 1024
```

`run_test.sh` 会：
1. 定位 CANN 与构建产物路径（必要时自动在 `build/` 下探测 aclnn 头与算子库）；
2. 编译 `scripts/test_aclnn_add_custom.cpp`；
3. 运行验证程序：构造 float16 输入 → 调用 `aclnnAddCustom` → 结果搬回 Host → 逐元素比对 `z == x + y`（按 float16 精度设容差）。

- 验证通过：输出 `[PASS] add_custom 验证通过：N 个元素全部满足 z == x + y`，退出码 0。
- 验证失败：输出 `[FAIL]` 及不一致元素样例，退出码非 0。

> **版本适配提示**：`aclnn_add_custom.h` 头文件名称/路径、`aclnn::Tensor` 构造形式随 CANN 版本与算子包（run 包）布局略有差异。`run_test.sh` 中 `ACLNN_INC` / `OP_LIB` 与 `test_aclnn_add_custom.cpp` 中标注 `[版本适配]` 的位置请按实际生成的接口调整；其余内存管理、算子调用、结果比对逻辑通用。

## 6. 关键设计说明

### 6.1 Host 侧 Tiling

`op_host/add_custom.cpp` 中 `optiling::TilingFunc`：

- 读取输入 shape，计算总元素数 `totalLength = N2 * N1`，写入 `TilingData`；
- 通过 `PlatformAscendC` 获取核数，设置启动核数 `numBlocks`（纯向量算子优先按 AIV 核切分，回退 AIC 核数）；
- 本算子不需要额外 workspace（`workspace = 0`）；
- 主块大小 `tileLength = 128` 个元素（= 256 字节），满足搬运对齐，可按芯片向量宽度调整。

`TilingData` 采用标准 C++ 结构体定义（`op_kernel/add_custom_tiling.h`），Host 侧 `context->GetTilingData<AddCustomTilingData>()` 填充，Kernel 侧 `REGISTER_TILING_DEFAULT` + `GET_TILING_DATA` 读取，一套代码同时支持动态/静态编译。

> 共享头文件 `add_custom_tiling.h` 放置在 `op_kernel/` 下，是因为 `npu_op_kernel_sources(KERNEL_DIR ./)` 会将该目录（含头文件）整体打包进算子包，Kernel 编译期需要它；Host 侧通过相对路径 `#include "../op_kernel/add_custom_tiling.h"` 复用。Host 侧的"tiling 逻辑"（`TilingFunc`）位于 `op_host/add_custom.cpp`。

### 6.2 Kernel 侧计算

`op_kernel/add_custom.cpp`：

- **多核切分**：按 `GetBlockNum()` / `GetBlockIdx()` 将 `totalLength` 均匀切分为若干连续段（向上取整 + 尾段截断，保证不重不漏），每核处理自己的一段；
- **核内切块**：每核数据再按 `tileLength` 个元素一块循环，尾块按实际长度处理；
- **向量化**：计算使用 AscendC 向量指令 `Add(dst, a, b, len)` 批量完成 `z = x + y`，无标量循环；
- **双缓冲**：`TPipe`/`TQue` 队列 `InitBuffer(num=2)` 分配 Ping/Pong 两组缓冲，使 搬入(GM→UB) / 计算(UB) / 搬出(UB→GM) 跨数据块流水重叠，提升向量单元利用率；
- 核函数末尾 `PipeBarrier<PIPE_ALL>()` 等待所有异步搬运/计算完成。

### 6.3 原型与推导

- 输入 `x`、`y` 与输出 `z` 均声明为 `DT_FLOAT16` + `FORMAT_ND`、`REQUIRED`；
- 注册 `InferShape`（`z` 与 `x` 同 shape）与 `InferDataType`（`z` 与 `x` 同 dtype），支持图模式推导；
- 通过 `AICore().SetTiling(...)` 关联 Tiling 函数，`AddConfig("<series>")` 声明目标芯片系列。

## 7. 交付说明

- 本工程为**源码交付**，仅包含上述 6 项及其子目录内容；
- 不包含任何 Git 元数据（`.git/`、`.gitignore` 等）、缓存、编译产物、日志、压缩包或无关文件；
- `build/` 目录为执行 `./build.sh` 后生成的构建产物，不属于交付源码；
- 交付目录未执行 `git init`。
