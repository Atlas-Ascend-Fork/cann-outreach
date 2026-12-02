# add_custom 算子工程（Ascend C）

## 1. 算子功能

本工程基于 **Ascend C 编程语言**实现自定义算子 **`add_custom`**：对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`。

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom`（OpType：`AddCustom`） |
| 数学公式 | `z = x + y`（逐元素相加） |
| 输入 | `x`、`y` —— 2 维张量 `[N2, N1]`，float16，ND 格式 |
| 输出 | `z` —— 与 `x` 同形状、同类型（float16，ND） |

### 工程结构

```
add_custom/
├── CMakeLists.txt            # 顶层构建配置（声明算子包，添加子目录）
├── build.sh                  # 构建入口脚本（配置 + 编译 + 打包）
├── README.md                 # 本文档
├── op_host/                  # Host 侧实现和 Tiling 文件
│   ├── CMakeLists.txt        # Host 侧构建配置（代码生成、aclnn 库、Tiling 库）
│   ├── add_custom.cpp        # 算子原型注册、InferShape/InferDataType、Tiling 函数
│   └── add_custom_tiling.h   # Tiling 数据结构（Host 与 Kernel 共用）
├── op_kernel/                # Kernel 侧实现
│   ├── CMakeLists.txt        # Kernel 侧构建配置
│   └── add_custom.cpp        # Ascend C 核函数实现（三级流水 + 双缓冲）
└── scripts/                  # 辅助脚本及测试/验证脚本
    ├── CMakeLists.txt        # 验证程序构建配置
    ├── test.sh               # 一键验证脚本（编译并运行验证程序）
    ├── test_add_custom.cpp   # 验证程序（aclnn 单算子 API 调用，与参考实现比对）
    └── clean.sh              # 清理构建产物
```

### 实现要点

- **Host 侧（op_host/）**：以 `OpDef` + `OP_ADD` 注册算子原型（x、y、z 均为必选、float16、ND）；`InferShape` 推导输出 shape 与输入 x 相同，`InferDataType` 推导输出类型与输入 x 相同；Tiling 函数按输入 shape 计算总元素数 `totalLength`，并指定 8 个 AIV（Vector）核参与计算。
- **Kernel 侧（op_kernel/）**：矢量编程范式，`CopyIn`（GM→UB，MTE2）→ `Compute`（`AscendC::Add`，VEC）→ `CopyOut`（UB→GM，MTE3）三级流水，队列双缓冲（`BUFFER_NUM = 2`）。
- **验证（scripts/）**：验证程序通过 aclnn 单算子 API（`aclnnAddCustom`）调用算子，并与 Host 侧参考实现逐元素比对。

## 2. 适用环境

| 项目 | 要求 |
| --- | --- |
| 操作系统 | Linux（昇腾 AI处理器官方运行环境） |
| CANN | 8.0.RC2 及以上版本（本工程使用 `npu_op_*` 系列 CMake modules 与 `OpDef` 原型注册方式） |
| AI 处理器 | 默认构建目标 `ascend910b`（Atlas A2 系列等）；其他型号（如 `ascend310p1`）需同步修改构建配置，见下文说明 |
| 编译工具链 | CMake ≥ 3.19，GCC/G++ ≥ 7.5，Make，Python 3（与所用 CANN 版本的环境要求一致） |

> **构建目标一致性**：AI 处理器型号需在两处保持一致 ——
> 1. 顶层 `CMakeLists.txt` 中的 `ASCEND_SOC_SERIES`（默认 `ascend910b`）；
> 2. `op_host/add_custom.cpp` 中 `AddConfig("ascend910b")`。
>
> 更换硬件时请两处同步修改，取值以所安装 CANN 版本支持的型号为准。

## 3. 编译

### 3.1 加载 CANN 环境变量

每次打开新终端时都需要重新执行：

```bash
source /usr/local/Ascend/cann/set_env.sh
```

（CANN 安装在其他路径时，请将上述路径替换为实际安装路径，或设置 `CANN_HOME` 环境变量。）

### 3.2 一键构建（推荐）

```bash
cd add_custom
./build.sh
```

指定其他构建目标：

```bash
SOC_SERIES=ascend310p1 ./build.sh
```

### 3.3 手动构建

```bash
cd add_custom
cmake -S . -B build -DASCEND_SOC_SERIES=ascend910b
cmake --build build --target binary package --parallel 8
```

### 3.4 构建产物与安装

编译成功后，产物为 `.run` 格式的算子安装包：

```
build/custom_opp_<os>_<arch>.run
```

在工程根目录执行安装，将算子部署到 CANN 目录：

```bash
./build/custom_opp_*.run
```

安装完成后，算子库和头文件部署到 `$ASCEND_OPP_PATH/vendors/customize/` 下：

```
customize/
├── op_api        # 单算子 API 头文件（aclnn_add_custom.h）和动态库（libcust_opapi.so）
├── op_impl       # Kernel 二进制（.o）和 Tiling 动态库
├── scripts       # 算子包维护脚本
└── version.info  # 版本信息
```

## 4. 验证方法

### 4.1 一键验证（推荐）

```bash
# 前置：CANN 环境已加载、算子包已安装（见第 3 节）
bash scripts/test.sh
```

脚本会自动编译 `scripts/test_add_custom.cpp` 验证程序并运行。

### 4.2 验证逻辑与成功标志

验证程序执行流程：

1. 创建 2 维 `[256, 256]`、float16、ND 格式的输入张量 `x`、`y` 并拷入 Device；
2. 调用 `aclnnAddCustomGetWorkspaceSize` / `aclnnAddCustom` 执行算子；
3. 将输出 `z` 拷回 Host，与参考实现 `x + y` 逐元素比对。

**成功标志**：程序输出

```
test pass
```

若输出 `test failed` 或 `ACL Error`，请检查：CANN 环境变量是否已加载、算子包是否已安装、构建目标与实际硬件型号是否一致。

### 4.3 数据规模约束

默认 Tiling 配置下（`NUM_BLOCKS = 8`、`TILE_NUM = 8`、`BUFFER_NUM = 2`），待计算张量的总元素数 `totalLength` 需满足：

- 可被 `8 × 8 × 2 = 128` 整除（保证每核分块数为整数）；
- 32 字节对齐（即 `totalLength` 为 `2048` 的倍数）。

验证用例 `[256, 256]`（`totalLength = 65536`）满足上述约束。如需验证其他 2 维 shape，请按此约束选择规模，或调整 `op_host/add_custom.cpp` 中的 `NUM_BLOCKS` / `TILE_NUM`。

## 5. Tiling 与流水参数说明

| 参数 | 位置 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `NUM_BLOCKS` | op_host/add_custom.cpp | 8 | 参与计算的 AIV 核数 |
| `TILE_NUM` | op_host/add_custom.cpp | 8 | 每个核上总计算数据的分块数 |
| `BUFFER_NUM` | op_kernel/add_custom.cpp | 2 | 每个队列的双缓冲 tensor 数量 |
| `totalLength` | Tiling 数据 | =N2×N1 | 总计算数据量（元素个数） |
| `tileLength` | Kernel 侧计算 | blockLength/tileNum/BUFFER_NUM | 每个分块的元素个数 |

## 6. 常见问题

- **提示动态库 `not found`**：确认 `LD_LIBRARY_PATH` 包含 `$ASCEND_OPP_PATH/vendors/customize/op_api/lib`（`scripts/test.sh` 已自动设置）。
- **更换 AI 处理器型号**：同步修改顶层 `CMakeLists.txt` 的 `ASCEND_SOC_SERIES` 与 `op_host/add_custom.cpp` 中 `AddConfig` 的型号，再重新执行 `./build.sh` 与算子包安装。
- **清理构建产物**：`bash scripts/clean.sh`（清除 `build/` 与 `scripts/build/`，不删除源码）。
