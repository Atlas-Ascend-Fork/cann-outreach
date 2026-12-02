# add_custom 算子工程

基于 **Ascend C** 编程框架实现的自定义算子 `AddCustom`，对两个输入张量 `x`、`y`
执行逐元素加法，输出结果张量 `z`。

## 1. 算子功能

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `AddCustom` |
| 数学公式 | `z = x + y`（逐元素加法） |
| 输入 `x` | 张量，float16，ND 格式，2 维形状 `[N2, N1]` |
| 输入 `y` | 张量，float16，ND 格式，2 维形状 `[N2, N1]`，与 `x` 同形 |
| 输出 `z` | 张量，float16，ND 格式，形状与 `x` 相同 |

- **数据类型**：`float16`（半精度浮点）。
- **数据格式**：`ND`。
- **Shape**：2 维，例如 `[N2, N1]`。Shape 推导规则为输出 `z` 的形状等于输入 `x`
  的形状。

核函数在 AI Core 上以**三级流水（搬入 CopyIn → 计算 Compute → 搬出 CopyOut）**
方式实现，采用双缓冲（`BUFFER_NUM = 2`）以重叠数据搬运与向量计算。

## 2. 适用环境

| 项目 | 要求 |
| --- | --- |
| 软件框架 | CANN（Ascend C 算子开发框架，`7.0.0` 及以上版本推荐） |
| 编程语言 | C++（Host 侧）+ Ascend C（Kernel 侧） |
| 构建工具 | CMake `>= 3.19.0`、C++ 编译器（g++） |
| 算子工具链 | CANN 提供的 `npu_op_*` CMake 接口、`bisheng`（Ascend C 编译器）、`msopgen`（可选，工程可由其生成） |
| 运行硬件 | 昇腾 AI 处理器（本工程注册支持 `ascend910` / `ascend310p` / `ascend310b` / `ascend910b`） |
| 测试工具 | CANN 提供的 `msopst`（算子 ST 测试工具，见 `scripts/run_test.sh`） |

> 说明：`ascend310p` / `ascend310b` 对应昇腾 310 系列，`ascend910` /
> `ascend910b` 对应昇腾 910 系列。实际编译目标由 `ASCEND_SOC_SERIES` 指定
> （默认 `ascend910b`），请根据实际部署环境选择同系列型号。

## 3. 工程结构

```
add_custom/
├── op_host/                     # Host 侧实现
│   ├── add_custom.cpp           # 算子原型注册、Shape 推导、Tiling 实现
│   ├── add_custom_tiling.h      # Tiling 数据结构定义（Host / Kernel 共享）
│   └── CMakeLists.txt           # Host 侧 CMake 配置（Tiling/原型/aclnn 库）
├── op_kernel/                   # Kernel 侧实现
│   ├── add_custom.cpp           # Ascend C 核函数实现（三级流水）
│   └── CMakeLists.txt           # Kernel 侧 CMake 配置（npu_op_kernel_*）
├── scripts/                     # 辅助脚本与测试 / 验证脚本
│   ├── add_custom_case.json     # 算子 ST 测试用例定义
│   └── run_test.sh              # 基于 msopst 的 ST 测试运行脚本
├── build.sh                     # 构建入口脚本（配置 / 编译 / 打包 / 部署）
├── CMakeLists.txt               # 顶层 CMake 构建配置
└── README.md                    # 本说明文档
```

- `op_host/`：存放 Host 侧实现与 Tiling 文件。`add_custom.cpp` 完成算子原型
  注册（输入 / 输出 / 数据类型 / 数据格式 / Shape 推导 / Tiling 函数绑定 /
  支持的 AI 处理器型号声明）；`add_custom_tiling.h` 定义 Host 与 Kernel 共享的
  Tiling 数据结构并注册到算子。
- `op_kernel/`：存放 Kernel 侧 Ascend C 实现。`add_custom.cpp` 中
  `KernelAdd` 类完成内存初始化（`Init`）与核心计算（`Process`），入口函数
  `add_custom` 获取 Tiling 数据并驱动算子类。
- `scripts/`：存放测试 / 验证脚本，统一在此目录，不另建 `test/` 或 `tests/`。

## 4. 编译命令

### 4.1 前置条件

1. 已安装 CANN 软件包，并配置好环境变量（如 `ASCEND_HOME_PATH` /
   `ASCEND_CANN_PACKAGE_PATH` 指向 CANN 安装路径）。
2. 已安装 CMake `>= 3.19.0`。

### 4.2 执行编译

在工程根目录（`add_custom/`）下执行构建入口脚本：

```bash
cd add_custom
./build.sh
```

默认 `target=package`，脚本会完成**配置 → 编译 → 打包 → 部署**，并在 `build_out/`
目录下生成算子安装包 `cust*.run`（例如 `cust_opp_ubuntu_x86_64.run`）。

也可以指定构建目标：

```bash
./build.sh binary     # 仅编译算子二进制
./build.sh package    # 编译并打包（默认）
```

> 如需覆盖 CANN 路径 / 目标型号 / 厂商名，可在执行前设置环境变量，例如：
>
> ```bash
> export ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/latest
> export ASCEND_SOC_SERIES=ascend910b
> export VENDOR_NAME=customize
> ./build.sh
> ```
>
> 上述参数同样可由 CMake 参数传入（`-DASCEND_CANN_PACKAGE_PATH=...`、
> `-DASCEND_SOC_SERIES=...`、`-Dvendor_name=...`）。

### 4.3 部署算子包

打包成功后 `build.sh` 会自动执行 `./cust*.run` 将算子安装到 OPP 算子库
（默认 `vendors/customize` 目录）。如需手动部署或指定安装路径：

```bash
cd build_out
./cust*.run                          # 安装到默认路径
./cust*.run --install-path=<path>    # 安装到指定路径
```

若指定了 `--install-path`，使用前需执行
`source <path>/vendors/<vendor_name>/bin/set_env.bash`，将算子路径追加到
`ASCEND_CUSTOM_OPP_PATH` 环境变量。

## 5. 验证方法

本工程提供基于 CANN **`msopst`** ST 测试工具的验证方式，脚本位于 `scripts/`。

### 5.1 测试用例

`scripts/add_custom_case.json` 定义了 ST 测试用例：输入 `x`、`y` 形状均为
`[8, 2048]`，类型 `float16`，格式 `ND`，取值范围 `[0.1, 1.0]`（均匀分布）；
输出 `z` 形状为 `[8, 2048]`。可按需修改 shape 覆盖更多场景。

### 5.2 执行验证

在算子已编译并部署、且运行环境存在昇腾 NPU 的前提下：

```bash
cd add_custom/scripts
./run_test.sh
```

脚本会设置所需环境变量，并调用：

```bash
msopst run -i ./add_custom_case.json -soc <soc_version> -out <out_dir>
```

执行成功后会打印类似结果，表示测试通过：

```
------------------------------------------------------------------------
- test case count: 1
- success count: 1
- failed count: 0
------------------------------------------------------------------------
```

详细结果保存在输出目录下的 `st_report.json` 文件中。

> 说明：`-soc` 参数为昇腾 AI 处理器型号（脚本默认取 `ascend910b`，可用
> 环境变量 `SOC` 覆盖）。`msopst` 工具位于 CANN 安装路径的
> `python/site-packages/bin/` 目录下。

## 6. 备注

- 本工程为**完整可交付的算子工程**，包含 Host / Kernel 实现、CMake 构建配置、
  构建入口脚本与验证脚本，可直接在配置好 CANN 环境的机器上编译验证。
- Kernel 侧通过 `DTYPE_X` / `DTYPE_Y` / `DTYPE_Z` 宏引用数据类型，与算子原型
  声明的数据类型（float16）保持一致；若后续扩展数据类型，需同步更新 Host 侧
  原型注册与 Kernel 实现。
- Tiling 中 `BLOCK_DIM`（使用核数）与 `TILE_NUM`（每核分块数）为默认配置，
  针对特定形状 / 硬件可进一步调优以提升性能。
