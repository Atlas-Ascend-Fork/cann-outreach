# add_custom 自定义算子（AscendC）— 可构建工程

逐元素加法算子：`z = x + y`。本工程为可直接编译的 CANN 8.0 自定义算子工程，含完整 CMake 构建配置（`CMakePresets.json` + `CMakeLists.txt` ×3 + `build.sh`）。

## 算子规格

| 项 | 值 |
|---|---|
| 算子类型 | `AddCustom`（大驼峰；实现文件名与核函数名为 `add_custom`） |
| 功能 | 逐元素加法 `z = x + y` |
| 输入 | x, y：float16，ND 格式 |
| 输出 | z：float16，ND 格式 |
| Shape | 2 维 [N2, N1]（按元素个数实现，兼容任意维数与动态 shape） |
| 开发框架 | AscendC（CANN 8.0+） |
| 目标芯片 | 昇腾 910B |

## 目录结构

```
AddCustom/
├── README.md                       # 本文件
├── add_custom.json                 # 算子原型定义（msopgen gen 输入）
├── CMakePresets.json               # 编译配置入口（CANN 路径 + 芯片型号）
├── CMakeLists.txt                  # 工程顶层 CMakeLists（msopgen 模板）
├── build.sh                        # 编译入口脚本
├── op_host/
│   ├── CMakeLists.txt              # host 侧构建
│   └── add_custom.cpp              # host：原型注册 + shape/类型推导 + tiling
└── op_kernel/
    ├── CMakeLists.txt              # kernel 侧构建
    ├── add_custom.cpp              # kernel：多核切分 + 分块 Add 计算
    └── add_custom_tiling.h         # Tiling 数据结构（host/kernel 共用）
```

> **关于 CMake 构建**：CANN 8.0 的算子工程编译还依赖 CANN 自带的 `cmake/`（`config.cmake` / `func.cmake` / `intf.cmake` / `makeself.cmake` / `util/`）与 `scripts/`、`framework/` 目录。这些是 **CANN 内部、按版本生成** 的构建脚本，不随源码手写，由 `msopgen gen` 生成（见「构建流程」第 1 步）。`op_host/`、`op_kernel/` 才是开发者维护的实现代码；根目录的 `CMakeLists.txt` / `build.sh` / `CMakePresets.json` 为对应模板，msopgen 会按你的 CANN 版本生成精确版本。

## 构建流程（在已安装 CANN 的昇腾 NPU Linux 机器上执行）

### 0. 准备环境

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh   # 按实际安装路径修改
msopgen gen -h                                        # 确认 msopgen 可用（CANN 8.0+）
```

### 1. 用 msopgen 生成完整工程骨架（含 CANN 内部 cmake/ 脚本）

在本目录（`add_custom.json` 所在目录）执行：

```bash
# -c 芯片参数：910B 用 ai_core-ascend910b；910C 用 ai_core-ascend910_93；其余见 msopgen gen -h
msopgen gen -i add_custom.json -c ai_core-ascend910b -lan cpp -out ./AddCustom_build
```

> 生成后 `AddCustom_build/` 包含：`build.sh`、`CMakeLists.txt`、`CMakePresets.json`、`cmake/`、`scripts/`、`framework/`、`op_host/`、`op_kernel/`。

### 2. 覆盖算子实现代码（3 个文件）

```bash
cp op_host/add_custom.cpp        AddCustom_build/op_host/
cp op_kernel/add_custom.cpp      AddCustom_build/op_kernel/
cp op_kernel/add_custom_tiling.h AddCustom_build/op_kernel/
```

### 3. 配置 CANN 路径与芯片

编辑 `AddCustom_build/CMakePresets.json`：

- `ASCEND_CANN_PACKAGE_PATH` → 本机 CANN 安装路径
- `ASCEND_COMPUTE_UNIT` → `ascend910b`（与目标芯片、`op_host` 的 `AddConfig` 一致）

### 4. 编译

```bash
cd AddCustom_build
bash build.sh
# 产物：build_out/custom_opp_<os>_<arch>.run
```

### 5. 安装算子包

```bash
cd build_out
./custom_opp_ubuntu_x86_64.run                 # 默认装到 $HOME/vendors/customize
# 或指定目录：./custom_opp_*.run --install-path=<path>
```

### 6. source 环境

```bash
source $HOME/vendors/customize/bin/set_env.bash
```

### 7. 精度验证

用 `aclnnAddCustom`（安装后 `cust_opapi` 生成的单算子 API）调用算子，随机 fp16 输入对照 numpy golden，判据 `|diff| ≤ 1e-2 + 1e-2×|ref|`。

## 实现要点

### Tiling 设计

| 参数 | 值 | 说明 |
|---|---|---|
| BLOCK_DIM | 8 | AI Core 个数；每核处理 `ceil(totalLength/8)` 个连续元素，最后一核处理余数 |
| TILE_NUM | 32 | 每核预期切分的块数 |
| MAX_TILE_LEN | 8192 | 单块元素上限（fp16 16KB）；x/y/z 三队列双缓冲，UB 占用 96KB < 192KB |

### Kernel 流程

多核切分：每核处理 `ceil(totalLength / coreNum)` 个连续元素；当某核的 `offset` 已到达/超过数据末尾（小块 + 多核时常见）时，把该核 `remain` 置 0 直接跳过，避免 `totalLength - offset` 发生 uint32 无符号下溢后触发越界 `DataCopy`。

每核循环：MTE2 把一块 x、y 搬入 UB → `AscendC::Add`（Vector 单元）→ MTE2 把 z 搬回 GM，直到本核数据耗尽。双缓冲（`InitPipe` 每队列 2 个 buffer）使数据搬运与向量计算流水重叠。

## 芯片适配

- `op_host/add_custom.cpp` 中的 `AddConfig("ascend910b")`、`msopgen -c` 参数、`CMakePresets.json` 的 `ASCEND_COMPUTE_UNIT` 三者必须与目标芯片一致。
- 910C（分离架构）上仅 Vector 计算时，`BLOCK_DIM` 建议设为 AIV 核数（`GetCoreNumAiv` 查询）。

## 验证

1. **NPU 精度测试**：安装算子包后，用 aclnn 接口调用算子对照 numpy golden（见「构建流程」第 7 步）。
2. **tiling 边界**：多核切分 + 分块的元素区间在 0 ~ 4M 规模下不重不漏（含 0~24 的“空核”边界，曾触发 uint32 下溢），可按 uint32 语义离线核对。

## 注意事项

- 本项目在 Windows 上编写，**本机无法编译 AscendC 代码**（需要 CANN 工具链 + NPU 环境），请在 NPU Linux 机器上按上述流程构建验证。
- 算子命名为 `AddCustom`，为避免与 CANN 内置 `Add` 算子类型名冲突（自定义算子与内置算子注册在同一 op 库中）。
- CANN 版本：代码采用「标准 C++ TilingData 定义」方式（`REGISTER_TILING_DEFAULT` + `GET_TILING_DATA`），CANN 8.0.RC2 起支持；更早版本请改用 `BEGIN_TILING_DATA_DEF` 宏方式（参考 CANN 官方文档「Host侧tiling实现」章节）。
- `op_kernel/` 下必须包含 kernel 实现依赖的全部文件（源码发布时只打包该目录）；本算子 `add_custom.cpp` 与 `add_custom_tiling.h` 均在该目录。
