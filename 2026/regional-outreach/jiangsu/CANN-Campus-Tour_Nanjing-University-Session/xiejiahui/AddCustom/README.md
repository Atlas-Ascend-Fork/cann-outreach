# add_custom 算子（Ascend C）

## 1. 算子定义

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom`（算子类型 `AddCustom`） |
| 功能 | 对两个输入张量 `x, y` 执行逐元素加法，返回结果张量 `z` |
| 数学公式 | `z = x + y` |
| shape | 2 维，`[N2, N1]`（动态 shape，运行时任意正整数维度） |
| 数据类型 | `float16` |
| 数据格式 | `ND`（内存连续） |

## 2. 工程结构

```
AddCustom/
├── add_custom.json              # 算子原型定义（msopgen 输入）
├── op_kernel/
│   ├── add_custom.cpp           # Kernel 侧实现（AI Core 上执行）
│   └── add_custom_tiling.h      # Tiling 数据结构（Host / Kernel 共用）
└── op_host/
    └── add_custom.cpp           # Host 侧实现（Tiling 计算 + Shape/DataType 推导 + 算子注册）
```

### 实现要点

- **Kernel（`op_kernel/add_custom.cpp`）**
  - ND 格式下 2 维张量内存连续，按 `totalLength = N2 * N1` 个元素一维处理；
  - 数据在 `GetBlockNum()` 个 AI Core 间均匀切分，余数元素分给靠前的核，保证无遗漏、无重复；
  - 每个核按不超过 `MAX_TILE_LEN = 256` 个元素的 tile 循环执行
    `搬入(DataCopy) → 计算(Add 向量指令) → 搬出(DataCopy)`，末块自动处理尾部长度；
  - 入口函数 `add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)`，
    参数顺序固定为「输入、输出、workspace、tiling」；通过
    `REGISTER_TILING_DEFAULT(AddCustomTilingData)` + `GET_TILING_DATA` 获取 Host 侧 Tiling 参数。
- **Tiling（`op_host/add_custom.cpp` 中 `TilingFunc`）**
  - 校验输入为 2 维；计算 `totalLength = N2 * N1` 写入 `AddCustomTilingData`；
  - `SetSimdNumBlocks(8)` 指定 8 个 AI Core 参与计算（可按芯片核数调整）。

## 3. 环境前提

- Linux 环境，已安装 CANN（含 `msopgen`、`msopst`、毕昇编译器），
  并已 `source set_env.bash`；
- 用 `npu-smi info` 查看板卡型号，下文以 `<soc>` 代指（如 `Ascend310P3`、`Ascend910B1`）。

## 4. 编译命令（完整流程）

### 4.1 用 msopgen 生成算子工程骨架

```bash
msopgen gen -i add_custom.json -c ai_core-<soc> -lan cpp -out AddCustomBuild
```

生成后 `AddCustomBuild/` 中已包含 `build.sh`、`CMakeLists.txt`、`CMakePresets.json`、
`cmake/`、`framework/`、`scripts/` 等骨架文件。

### 4.2 用本工程的源码文件覆盖模板文件

```bash
# Kernel 侧（覆盖并补充 tiling 头文件）
cp op_kernel/add_custom.cpp        AddCustomBuild/op_kernel/add_custom.cpp
cp op_kernel/add_custom_tiling.h   AddCustomBuild/op_kernel/add_custom_tiling.h

# Host 侧（覆盖 Tiling / Shape 推导 / 注册实现）
cp op_host/add_custom.cpp          AddCustomBuild/op_host/add_custom.cpp
```

> 说明：若 msopgen 模板把 tiling 头文件放在 `op_host/` 下，以本工程的
> `op_kernel/add_custom_tiling.h` 为准（Host 侧已按 `#include "../op_kernel/add_custom_tiling.h"` 引用）。

### 4.3 修改编译配置

编辑 `AddCustomBuild/CMakePresets.json`：

- `ASCEND_COMPUTE_UNIT`：填实际芯片型号（与 `npu-smi info` 的 Chip Name 一致）；
- `ASCEND_CANN_PACKAGE_PATH`：填 CANN toolkit 安装路径，如 `/usr/local/Ascend/latest`。

### 4.4 编译

```bash
cd AddCustomBuild
./build.sh
```

编译成功后在 `build_out/` 下生成自定义算子安装包 `custom_opp_<os>_<arch>.run`。

## 5. 部署

```bash
cd build_out
./custom_opp_<os>_<arch>.run
# 如需安装到指定路径：
# ./custom_opp_<os>_<arch>.run --install-path=<path>
```

安装后算子部署到当前环境 OPP 算子库的 `vendors/customize` 目录。

## 6. 测试

msopgen 骨架中 `testcase/st/` 带有测试用例定义 json，修改其中 shape 为 2 维
（如 `x/y: [8, 1024]`，dtype `float16`）后执行：

```bash
cd <CANN toolkit 安装路径>/tools/msopst
./msopst run -i <testcase.json 绝对路径> -soc <soc> -out <输出目录>
```

输出中检查 `z` 是否满足 `z = x + y`（逐元素相等 / 误差 0）。

## 7. 附：单独语法检查 Kernel（可选）

若只想快速验证 Kernel 能否被毕昇编译器编译（不生成算子包），可用 CMake + ASC 工具链：

```cmake
set(CMAKE_ASC_ARCHITECTURES "dav-3510" CACHE STRING "NPU architecture")
find_package(ASC)
project(add_custom_check LANGUAGES ASC)
add_executable(add_custom_check op_kernel/add_custom.cpp)
```

```bash
cmake -B build_check && cmake --build build_check
```

（`dav-3510` 请替换为实际芯片对应的架构版本号。）
