# add_custom 自定义算子（Ascend C）

基于 **Ascend C** 编程框架实现的逐元素加法自定义算子。

## 1. 算子功能

- **算子名称**：`add_custom`（算子类型 `AddCustom`，核函数入口 `add_custom`）
- **数学公式**：`z = x + y`（逐元素加法）
- **输入**：`x`、`y`，两个形状相同的张量
- **输出**：`z`，与输入同形状、同数据类型
- **数据类型**：`float16`（`DT_FLOAT16`）
- **数据格式**：`ND`（内存连续，最后一维紧凑排布）
- **Shape**：2 维，如 `[N2, N1]`（输出 shape 与输入一致）

## 2. 适用环境

| 项目 | 说明 |
| --- | --- |
| 硬件 | 昇腾 AI 处理器（AI Core）。默认构建目标 `ascend910b`（Atlas A2 训练系列 / Ascend 910B） |
| CANN 软件包 | 支持 `npu_op_*` CMake 接口的版本（CANN 8.0 RC 及以上，含 `find_package(ASC)` 与 `npu_op_package`） |
| 编译工具链 | CMake ≥ 3.19，GCC/G++ ≥ 7.5，Python（与所用 CANN 版本要求一致），Make |
| 操作系统 | 与 CANN 软件包一致的 Linux 环境（Ubuntu / CentOS 等） |

> **构建目标说明**：`ASCEND_SOC_SERIES`（CMake）与 Host 侧 `AddConfig(...)`（`op_host/add_custom.cpp`）
> 两处需保持一致，且取值需为合法的 AI 处理器系列标识（如 `ascend910b`、`ascend910a`、`ascend310p1`）。
> 更换硬件时，请同时修改这两处，并使用新的构建目录。

## 3. 工程结构

```
add_custom
├── build.sh                     # 编译入口脚本
├── CMakeLists.txt               # 顶层构建配置（声明算子包、添加子目录）
├── README.md                    # 本说明文档
├── op_host                      # Host 侧实现
│   ├── add_custom.cpp           #   算子原型注册（OpDef）、Shape/Dtype 推导、Tiling 实现
│   ├── add_custom_tiling.h      #   Tiling 数据结构（Host 与 Kernel 共同引用）
│   └── CMakeLists.txt           #   Host 侧构建（aclnn 调用代码 + Tiling 库）
├── op_kernel                    # 核函数（Kernel）侧实现
│   ├── add_custom.cpp           #   Ascend C 核函数实现（z = x + y）
│   └── CMakeLists.txt           #   核函数侧构建（Ascend C 编译）
└── scripts                      # 辅助脚本及测试/验证脚本
    ├── reference_check.py       #   纯 numpy 参考值核对脚本（无需 CANN 环境）
    ├── run_verify.sh            #   端到端验证运行脚本（编译并运行 aclnn 验证程序）
    └── aclnn_verify             #   aclnn 单算子调用验证工程（C++ / ACL）
        ├── main.cpp             #     验证主程序
        └── CMakeLists.txt       #     验证程序构建配置
```

> **关于 Tiling 头文件的位置**：`add_custom_tiling.h` 定义的是 Host 侧 Tiling 函数与 Kernel 侧
> 共同引用的 Tiling 数据结构，故放在 `op_host/` 下；`op_kernel/add_custom.cpp` 通过相对路径
> `#include "../op_host/add_custom_tiling.h"` 引用它。

## 4. 数据规模约束

Kernel 侧采用「AI Core 切分 + 双缓冲流水」实现，数据规模需满足：

```
totalLength / GetBlockNum() / tileNum / BUFFER_NUM == STATIC_TILE_LENGTH
```

默认参数：`NUM_BLOCKS=8`、`TILE_NUM=8`、`BUFFER_NUM=2`、`STATIC_TILE_LENGTH=128`，
因此 **`totalLength`（= `N2 * N1`）需等于 `16384`**，例如 shape = `[8, 2048]`、`[128, 128]`、`[256, 64]` 等。

如需支持其他规模，请同步调整：
- `op_host/add_custom.cpp` 中的 `NUM_BLOCKS`、`TILE_NUM`；
- `op_kernel/add_custom.cpp` 中的 `BUFFER_NUM`、`STATIC_TILE_LENGTH`。

## 5. 编译

### 5.1 前置准备

```bash
# 加载 CANN 环境变量（每次新终端都需要，路径按实际安装位置替换）
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
```

### 5.2 编译算子工程

在工程根目录（`add_custom/`）执行：

```bash
bash build.sh
```

该脚本等价于：

```bash
cmake -S . -B build -DASCEND_CANN_PACKAGE_PATH=<CANN包路径>
cmake --build build --target binary package --parallel 8
```

> 说明：`binary` 目标负责编译算子二进制相关产物（Host 库 / Tiling 库 / Kernel 二进制 / aclnn API 库），
> `package` 目标负责生成算子安装包（`.run`）。

### 5.3 编译产物

编译成功后，产物输出在 `build/` 目录下，包含 `.run` 格式的算子安装包 `custom_opp_*.run`。

## 6. 安装与部署

```bash
# 进入产物目录并安装（--install-path 可选，默认为 $ASCEND_OPP_PATH）
cd build
./custom_opp_*.run --install-path=$HOME/

# 安装完成后，加载算子包环境变量（路径按实际安装位置替换）
source $HOME/vendors/customize/bin/set_env.bash
```

安装后，算子库与头文件部署到 `$ASCEND_OPP_PATH/vendors/customize/` 下：

```
customize
├── op_api        # 单算子 API 头文件与动态库（aclnn_add_custom.h、libcust_opapi.so）
├── op_impl       # 核函数（Kernel）二进制（.o）与 Tiling 动态库
├── scripts       # 算子包维护脚本
└── version.info  # 版本信息
```

## 7. 验证方法

提供两种验证方式，脚本统一位于 `scripts/`。

### 7.1 参考值核对（无需 CANN 环境，纯 numpy）

`scripts/reference_check.py` 按目标 shape 生成 float16 输入并计算参考输出 `z = x + y`，
也可将设备实际输出文件与其比对。

```bash
# 仅生成并打印参考值（shape 需满足第 4 节约束，totalLength=16384）
python scripts/reference_check.py --shape 8 2048

# 生成参考值并保存
python scripts/reference_check.py --shape 8 2048 --save-ref z_ref.npy

# 与设备实际输出比对（x / y / out 支持 .npy 或 float16 原始 .bin）
python scripts/reference_check.py --shape 8 2048 --x x.npy --y y.npy --out z.npy
```

输出 `check pass` 表示设备结果与参考值一致（float16 容差 1e-2）。

### 7.2 端到端验证（aclnn 单算子调用，需在 NPU 环境运行）

`scripts/run_verify.sh` 会编译并运行 `scripts/aclnn_verify/` 下的 C++ ACL 验证程序，
该程序在 NPU 上实际调用 `aclnnAddCustom` 并校验 `z == x + y`。

前置：已完成第 5、6 节的编译与安装。

```bash
# 默认 CANN=/usr/local/Ascend/ascend-toolkit/latest，算子包=$HOME/vendors/customize
bash scripts/run_verify.sh

# 或显式指定路径
bash scripts/run_verify.sh <CANN包路径> <算子包vendors/customize目录>
```

运行成功时输出：

```
test pass (maxErr=0.000000)
```

### 7.3 验证成功标志

- 参考值核对：`check pass`
- 端到端验证：`test pass`

## 8. 常见问题

| 现象 | 排查建议 |
| --- | --- |
| CMake 配置报 `find_package(ASC)` 失败 | 确认已 `source set_env.sh`，或显式传入 `-DASCEND_CANN_PACKAGE_PATH=<path>` |
| 编译报目标不存在 / 目标名不匹配 | 确认 `ASCEND_SOC_SERIES` 与 `AddConfig(...)` 一致且为合法取值，并更换新的构建目录 |
| 运行报 `tileLength must match template tileLength` | 输入规模不满足第 4 节约束，请调整 shape 或 tiling 参数 |
| 运行报找不到 `libcust_opapi.so` / `aclnn_add_custom.h` | 确认算子包已安装且已 `source .../bin/set_env.bash`（`LD_LIBRARY_PATH` 包含 `op_api/lib`） |
