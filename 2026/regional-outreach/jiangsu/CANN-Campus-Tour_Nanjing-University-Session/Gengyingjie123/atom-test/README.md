# add_custom 自定义算子（Ascend C）

## 1. 算子定义

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom`（OpType: `AddCustom`） |
| 功能描述 | 对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z` |
| 数学公式 | `z = x + y` |
| Shape | 2 维，`[N2, N1]`（输入输出同 shape） |
| 数据类型 | `float16`（`DT_FLOAT16` / `ACL_FLOAT16`） |
| 数据格式 | `ND`（`FORMAT_ND` / `ACL_FORMAT_ND`） |
| 实现框架 | Ascend C（CANN 自定义算子，端到端 aclnn 算子包） |

## 2. 目录结构

```
.
├── AddCustom                 # 算子工程
│   ├── CMakeLists.txt        # 顶层 CMake：声明算子包、选择构建目标
│   ├── op_host               # Host 侧
│   │   ├── CMakeLists.txt    # 代码生成（aclnn API）+ Tiling 库构建
│   │   └── add_custom.cpp    # 算子原型注册、InferShape/InferDataType、Tiling
│   └── op_kernel             # 核函数（Kernel）侧
│       ├── CMakeLists.txt    # Kernel 库构建
│       ├── add_custom.cpp    # Ascend C 核函数实现（z = x + y）
│       └── add_custom_tiling.h  # Host/Kernel 共享的 Tiling 数据结构
└── AddCustomTest             # 端到端调用验证工程
    ├── CMakeLists.txt
    └── main.cpp              # 通过 aclnnAddCustom 调用并逐元素校验
```

## 3. 实现要点

- **核函数侧**（`op_kernel/add_custom.cpp`）：
  - 核间并行：`NUM_BLOCKS` 个 AI Core 通过 `GetBlockIdx()`/`GetBlockNum()` 对数据做切分。
  - 核内流水："搬入（MTE2）→ 计算（VEC）→ 搬出（MTE3）"，用 `SetFlag`/`WaitFlag` 事件标志做流水同步，`BUFFER_NUM = 2` 双缓冲。
  - 计算：矢量单元 `AscendC::Add(zLocal, xLocal, yLocal, tileLength)` 完成 `z = x + y`。
  - 数据搬运：`AscendC::DataCopy` 在 GM 与 UB 之间按分块搬运。
  - `DTYPE_X`/`DTYPE_Y`/`DTYPE_Z` 由构建期按 Host 原型注册的输入/输出数据类型（float16）生成。

- **Host 侧**（`op_host/add_custom.cpp`）：
  - 原型注册：`Input x/y`、`Output z` 均为 `DT_FLOAT16` + `FORMAT_ND`。
  - `InferShape`：输出 shape = 输入 x 的 shape（保持 2 维 `[N2, N1]`）。
  - `InferDataType`：输出数据类型 = 输入数据类型。
  - `Tiling`：计算 `totalLength`（元素总数）与 `tileNum`，写入共享的 `AddCustomTilingData` 传给核函数。

## 4. Tiling 数据量约束（重要）

核函数中 `Init` 的断言要求数据总量与 Host/Kernel 的切分参数严格配套：

```
totalLength / NUM_BLOCKS / TILE_NUM / BUFFER_NUM == STATIC_TILE_LENGTH
```

以默认值为例：

```
NUM_BLOCKS = 8, TILE_NUM = 8, BUFFER_NUM = 2, STATIC_TILE_LENGTH = 128
=> totalLength = 8 * 8 * 2 * 128 = 16384
```

即调用时张量总元素数必须是 16384（如 `shape = [8, 2048]`）。若需支持其他规模，请同步修改
`op_host/add_custom.cpp` 的 `NUM_BLOCKS`/`TILE_NUM` 与 `op_kernel/add_custom.cpp` 的
`BUFFER_NUM`/`STATIC_TILE_LENGTH`，并保持上述等式成立（各中间除法需整除）。

## 5. 前置环境

- 已安装 CANN，且当前终端已加载环境变量：

```bash
source /usr/local/Ascend/cann/set_env.sh
```

- 工具链：CMake ≥ 3.19、GCC/G++ ≥ 7.5、Make、Python（与所用 CANN 版本要求一致）。

## 6. 替换构建目标（SOC 系列）

工程默认构建目标为占位符 `ascendxxx`，编译前需替换为实际 AI 处理器系列（如 `Ascend910B`、
`Ascend310P3`、`AtlasA2` 等，具体取值以所装 CANN 版本支持范围为准）。两处需保持一致：

1. 顶层 `AddCustom/CMakeLists.txt` 的 `ASCEND_SOC_SERIES`（可用 `-D` 覆盖）
2. `op_host/add_custom.cpp` 中 `AddConfig("ascendxxx")`

## 7. 一键构建（推荐）：build.sh

`build.sh` 将「环境检查 → 编译算子包 → 部署 → 编译验证 → 运行验证」串成一条命令：

```bash
# 指定 SOC 系列，完成 编译 + 部署 + 验证
./build.sh -s Ascend910B

# 只编译并部署算子，跳过验证
./build.sh -s Ascend910B --skip-test
```

常用参数：

| 参数 | 说明 | 默认 |
| --- | --- | --- |
| `-s, --soc <series>` | AI 处理器系列 | `$ASCEND_SOC_SERIES` 或 `ascendxxx` |
| `-c, --cann <path>` | CANN 安装路径 | `/usr/local/Ascend/cann` |
| `-j, --jobs <n>` | 并行编译数 | `8` |
| `-k, --skip-test` | 跳过验证工程 | 关 |
| `-h, --help` | 帮助 | — |

> 注意：`-s` 指定的系列仍需在 `op_host/add_custom.cpp` 的 `AddConfig(...)` 中保持一致（见第 6 节）。

## 8. 手动编译

```bash
cd AddCustom
cmake -S . -B build -DASCEND_SOC_SERIES=<你的SOC系列>
cmake --build build --target binary package --parallel 8
```

编译成功后，`build` 目录下会生成 `.run` 格式的算子安装包。

## 9. 手动部署

```bash
./build/custom_opp_*.run
```

安装后算子包位于 `$ASCEND_OPP_PATH/vendors/customize/`。设置单算子 API 库路径：

```bash
export LD_LIBRARY_PATH=/usr/local/Ascend/cann/opp/vendors/customize/op_api/lib/:${LD_LIBRARY_PATH}
```

## 10. 手动验证

```bash
cd AddCustomTest
mkdir -p build && cd build
cmake ../ -DCMAKE_SKIP_RPATH=TRUE
make
cd ..
./output/execute_add_op
```

程序对 `shape = [8, 2048]` 的 float16 张量逐元素校验 `z = x + y`，输出 `test pass` 表示端到端流程跑通。

### 常见失败排查

- 输出 `test failed`、`ACL Error` 或动态库 `not found`：
  - 是否已 `source /usr/local/Ascend/cann/set_env.sh`；
  - 是否已按第 8 步正确部署并设置 `LD_LIBRARY_PATH`；
  - Host 侧与 Kernel 侧代码是否与第 4 步 Tiling 约束配套。
