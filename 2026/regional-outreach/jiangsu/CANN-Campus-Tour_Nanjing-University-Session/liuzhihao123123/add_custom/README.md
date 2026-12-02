# add_custom 自定义算子

## 1. 算子定义

| 项目 | 说明 |
| --- | --- |
| 算子名称 | add_custom |
| 功能 | 对两个输入张量 x、y 执行逐元素加法，返回结果张量 z |
| 数学公式 | z = x + y |
| Shape | 2 维，如 [N2, N1]（x、y 形状须一致） |
| 数据类型 | float16 |
| 数据格式 | ND |
| 开发语言 | Ascend C（CANN 自定义算子开发范式） |

## 2. 工程结构

```
add_custom/
├── AddCustom.json          # 算子信息: 输入 x、y / 输出 z, float16, ND（规格说明）
├── README.md
├── CMakeLists.txt          # 顶层 CMake: 串联 framework / op_host / op_kernel, 打包
├── CMakePresets.json       # CMake 预设 (芯片型号 / 打包选项 / CANN 路径)
├── build.sh                # 构建入口脚本
├── cmake/                  # CANN 官方构建工具链 (opbuild / CCE 编译 / 打包)
├── framework/              # framework 集成 CMakeLists
├── scripts/
│   ├── install.sh          # 安装脚本 (打包后执行, vendor_name 由构建时替换)
│   ├── upgrade.sh          # 升级脚本
│   └── help.info
├── op_host/
│   ├── CMakeLists.txt      # Host 侧构建: opbuild 生成 ops-info, 编 cust_op_proto/cust_optiling/cust_opapi
│   └── add_custom.cpp      # Host 侧: TilingFunc、InferShape/InferDataType、OpDef 注册
└── op_kernel/
    ├── CMakeLists.txt      # Kernel 侧构建: CCE 编译 (依赖 ops-info.json 定义 DTYPE_* 宏)
    ├── add_custom.cpp      # Ascend C Kernel: 双缓冲流水, DataCopy + Vector Add
    └── add_custom_tiling.h # Tiling 数据结构 (totalLength / tileNum)
```

> 构建链说明: 算子定义以 `op_host/add_custom.cpp` 中的 OpDef 注册为准 —— `opbuild` 工具会将其编译为
> `libascend_all_ops.so` 并提取算子信息，自动生成 `aic-<compute_unit>-ops-info.ini/json`，
> Kernel 侧 CCE 编译依赖该 json 生成 `DTYPE_X/DTYPE_Y/DTYPE_Z` 等宏；根目录 `AddCustom.json`
> 用于算子规格说明。

## 3. 设计说明

### Host 侧 (op_host/add_custom.cpp)

- **InferShape**：校验 x、y 均为 2 维且形状一致，否则返回 `GRAPH_FAILED`；输出 z 形状与 x 相同（逐元素运算）。
- **InferDataType**：输出 dtype 与输入 x 相同（float16）。
- **TilingFunc**：
  - `BLOCK_DIM = 8`：使用 8 个 AI Core 并行处理；
  - `TILE_NUM = 8`：单核内再切 8 个 tile，配合 Kernel 侧双缓冲（`BUFFER_NUM = 2`）流水执行；
  - 总元素数 `totalLength = N2 * N1` 需满足可被 `BLOCK_DIM * TILE_NUM * BUFFER_NUM`（即 128）整除，建议测试数据按此对齐（如 1024、4096 等）。
- **OpDef 注册**：声明输入 x、y，输出 z，均为 `DT_FLOAT16` / `FORMAT_ND`，并绑定 Tiling 函数与目标芯片配置。

### Kernel 侧 (op_kernel/add_custom.cpp)

采用 Ascend C 的 Pipe/Que 双缓冲流水模型：

1. **Init**：按 `GetBlockIdx()` 将各 AI Core 的 GM 数据切片为 `blockLength`，初始化 VECIN/VECOUT 队列；
2. **CopyIn**：`DataCopy` 将当前 tile 的 x、y 从 GM 拷入 UB；
3. **Compute**：Vector 单元执行 `AscendC::Add(zLocal, xLocal, yLocal, tileLength)`，即 z = x + y；
4. **CopyOut**：将结果 tile 写回 GM，释放 UB buffer；
5. 循环 `TILE_NUM * BUFFER_NUM` 轮，覆盖本核负责的全部数据。

## 4. 编译与使用流程（CANN 8.x 自定义算子）

1. **环境准备**：在装有 CANN 套件的 Linux 环境（昇腾主机/容器）中，`source` CANN 的 `set_env.sh`
   使 `ASCEND_HOME` 生效；如需指定芯片，可修改 `CMakePresets.json` 中的
   `ASCEND_COMPUTE_UNIT`（如 `ascend910b`）。
2. **编译打包**：工程根目录执行：
   ```bash
   bash build.sh
   ```
   构建产物位于 `build_out/`，包含：
   - Host 侧库：`cust_opsproto_rt2.0.so`（算子原型）、`cust_opmaster_rt2.0.so`（Tiling）、`cust_opapi.so`（AclNN API）；
   - Kernel 侧：按芯片型号编译的 `.o`/`.json`（`binary/<compute_unit>/`）；
   - 安装/升级脚本：`scripts/install.sh`、`scripts/upgrade.sh`。
   开启 `ENABLE_BINARY_PACKAGE` 时会额外生成 `custom_opp_*.run` 自解压安装包。
3. **安装**：
   ```bash
   bash build_out/scripts/install.sh   # 或手动将产物拷贝到 $ASCEND_HOME 对应目录
   ```
4. **验证**：可借助 AclNN 调用或 Kernel 直调（KernelLaunch）方式，构造 2 维 float16 输入
   （如 `[4, 256]`），校验 `z == x + y`。
   - 运行前设置环境变量指向自定义算子包：
     `export LD_LIBRARY_PATH=$ASCEND_HOME/opp/built-in/cust/op:$LD_LIBRARY_PATH`。

> 说明：本环境为 Windows 开发机，无 CANN 编译工具链，未执行编译；请在装有 CANN 套件的
> Linux 环境（昇腾主机/容器）中完成编译与验证。若 `CMakePresets.json` 中的默认路径与本机
> CANN 安装路径不一致，请同步修改 `ASCEND_CANN_PACKAGE_PATH`。
