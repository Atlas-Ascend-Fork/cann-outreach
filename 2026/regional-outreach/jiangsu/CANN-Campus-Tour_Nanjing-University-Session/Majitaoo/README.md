# AddCustom（add_custom）算子

基于 **Ascend C** 开发的逐元素加法自定义算子，面向 **CANN 8.0.RC2**（社区版）算子工程框架。

## 1. 算子说明

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom`（框架注册类型 `AddCustom`） |
| 功能 | 对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z` |
| 数学公式 | `z = x + y` |
| 输入 | `x`、`y`：float16，ND 格式 |
| 输出 | `z`：float16，ND 格式 |
| Shape | 2 维，如 `[N2, N1]`（要求元素总数能被 `核数 × TILE_NUM × BUFFER_NUM` 整除，见 3.1） |
| 数据格式 | ND |
| 开发框架 | Ascend C（CANN 8.0.RC2 自定义算子工程） |

> **命名说明**：msopgen 工具要求算子类型（OpType）采用大驼峰命名，因此框架内注册的算子类型为
> `AddCustom`；核函数名、源码文件名、算子包内核均使用 `add_custom`。二者是同一算子。

## 2. 目录结构

```
AddCustom/
├── CMakeLists.txt               # 工程顶层CMakeLists.txt
├── CMakePresets.json            # 编译配置项（芯片型号、CANN路径等）
├── build.sh                     # 编译入口脚本
├── add_custom.json              # 算子原型定义（msopgen工程生成输入）
├── README.md
├── op_host/                     # Host侧实现
│   ├── CMakeLists.txt
│   ├── add_custom.cpp           # 算子原型注册 + Shape推导 + Tiling实现
│   └── add_custom_tiling.h      # TilingData结构定义
├── op_kernel/                   # Kernel侧实现
│   ├── CMakeLists.txt
│   └── add_custom.cpp           # 算子核函数（Ascend C）
└── st/
    └── AddCustom_case.json      # ST测试用例定义
```

## 3. 实现设计

### 3.1 核函数（op_kernel/add_custom.cpp）

采用官方矢量编程范式的**三级流水 + 多核并行**设计：

1. **多核并行切分**：总数据量 `totalLength` 平均分配到 `GetBlockNum()` 个 AI Core，
   每个核处理 `blockLength = totalLength / GetBlockNum()` 个元素，
   各核通过 `GetBlockIdx()` 偏移各自的 Global Memory 地址。
2. **单核数据切块（Tiling）**：单核数据切成 `TILE_NUM = 8` 块，每块再按双缓冲
   （`BUFFER_NUM = 2`）划分，`tileLength = blockLength / TILE_NUM / BUFFER_NUM`。
3. **三级流水**：
   - `CopyIn`：`DataCopy` 将 GM 数据搬入 UB 的 LocalTensor，`EnQue` 入 VECIN 队列；
   - `Compute`：`DeQue` 取出输入，调用矢量双目指令 `Add` 完成 `z = x + y`，结果入 VECOUT 队列；
   - `CopyOut`：`DeQue` 取出输出，`DataCopy` 搬回 GM。
   通过 `TPipe` + `TQue` 双缓冲实现搬入/计算/搬出三级流水并行。
4. **TilingKey 分支**：Host 侧 `SetTilingKey(1)`，Kernel 侧 `TILING_KEY_IS(1)` 匹配执行。
5. **数据类型宏**：`DTYPE_X/DTYPE_Y/DTYPE_Z`、`GET_TILING_DATA`、`TILING_KEY_IS` 均由框架
   根据算子原型注册的数据类型在 kernel 编译期自动生成/注入，无需手工定义。

**数据规模约束**：`totalLength` 必须是 `BLOCK_DIM × TILE_NUM × BUFFER_NUM = 8 × 8 × 2 = 128`
（元素个数）的整数倍，例如 shape `[8, 2048]`（16384 个元素）满足要求。

### 3.2 Tiling（op_host/add_custom_tiling.h、add_custom.cpp）

- `TilingData` 定义 2 个字段并通过 `REGISTER_TILING_DATA_CLASS` 注册到 `AddCustom` 算子：
  - `totalLength`：总计算数据量（元素个数）；
  - `tileNum`：每个核上总计算数据分块个数（`TILE_NUM = 8`）。
- `TilingFunc`：从 TilingContext 读取输入 shape 计算 `totalLength`，`SetBlockDim(8)`
  设置参与计算的核数，序列化保存 TilingData，设置 TilingKey 为 1，workspace 置 0。

### 3.3 算子原型注册（op_host/add_custom.cpp，namespace ops）

- 输入 `x`、`y` 与输出 `z` 均为 `REQUIRED`、`float16`、`ND`；
- 通过 `SetInferShape` 关联 Shape 推导（输出 shape 等于输入 x 的 shape）；
- 通过 `AICore().SetTiling` 关联 Tiling 函数，`AICore().AddConfig("ascend910b")`
  注册支持的 AI 处理器型号（**请替换为实际芯片型号**，如 `ascend310p`）。

## 4. 编译与部署（Linux + CANN 8.0.RC2）

### 4.1 环境准备

```bash
# 加载CANN环境（按实际安装路径调整）
source /usr/local/Ascend/ascend-toolkit/set_env.bash   # 社区版常见路径
# 或 source /usr/local/Ascend/cann/set_env.sh
```

### 4.2 修改 CMakePresets.json

| 配置项 | 说明 |
| --- | --- |
| `ASCEND_COMPUTE_UNIT` | 昇腾 AI 处理器型号，`npu-smi info` 查看（如 `ascend910b`、`ascend310p`）。**同时需修改 `op_host/add_custom.cpp` 中的 `AddConfig(...)` 保持一致** |
| `ASCEND_CANN_PACKAGE_PATH` | CANN 软件包安装路径（如 `/usr/local/Ascend/cann`） |

### 4.3 编译

```bash
cd AddCustom
./build.sh
```

编译成功后在 `build_out/` 目录生成算子安装包 `custom_opp_<os>_<arch>.run`
（如 `custom_opp_ubuntu_x86_64.run`）。

### 4.4 部署

```bash
cd build_out
./custom_opp_*.run
# 如需安装到指定路径:
# ./custom_opp_*.run --install-path=<path>
```

安装后算子部署至 OPP 算子库 `vendors/customize` 目录。若使用了 `--install-path`，
使用前需执行 `source <path>/vendors/customize/bin/set_env.bash`。

## 5. ST 测试（msopst）

算子部署完成后，使用 CANN 提供的 `msopst` 工具运行 ST 测试用例 `st/AddCustom_case.json`：

```bash
# 配置环境变量（按实际安装路径调整）
export DDK_PATH=$HOME/Ascend/ascend-toolkit/latest
export NPU_HOST_LIB=$HOME/Ascend/ascend-toolkit/latest/runtime/lib64/stub

# 进入msopst工具所在目录，生成并执行测试用例
cd $HOME/Ascend/ascend-toolkit/latest/python/site-packages/bin
./msopst run -i <AddCustom工程路径>/st/AddCustom_case.json -soc <soc_version> -out <输出目录>
```

测试用例说明：输入 `x`、`y` 均为 shape `[8, 2048]` 的 float16 均匀分布张量
（值域 [0.1, 1.0]），期望 `success count: 1`。详细结果见输出目录下的
`st_report.json`。

## 6. 常见问题

1. **cmake 版本低于 3.19**：`build.sh` 已自动降级为命令行传参方式，无需处理。
2. **切换芯片型号**：同时修改 `CMakePresets.json` 的 `ASCEND_COMPUTE_UNIT` 和
   `op_host/add_custom.cpp` 的 `AddConfig(...)`，保持一致。
3. **kernel 中 `DTYPE_X` 等宏报错**：这些宏由框架在 kernel 编译期根据算子原型
   注册的数据类型生成，不要手工定义；若报“找不到 DTYPE_XX”，通常是可选输入在
   当前模型下未传入导致对应宏未生成，需用 `#if defined(DTYPE_X)` 隔离分支。
4. **框架版本差异导致编译失败（兜底方案）**：用本工程自带的 `add_custom.json`
   通过 msopgen 重新生成工程骨架，再把 3 个已实现的文件拷回：

   ```bash
   msopgen gen -i add_custom.json -c ai_core-<soc_version> -lan cpp -out ./regen
   cp op_host/add_custom.cpp op_host/add_custom_tiling.h ./regen/op_host/
   cp op_kernel/add_custom.cpp ./regen/op_kernel/
   cd regen && ./build.sh
   ```

5. **Shape 要求**：元素总数需为 128 的整数倍（8 核 × 8 分块 × 2 双缓冲）；
   其他 2 维 shape（如 `[4, 1024]`）同样适用。
