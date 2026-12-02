# add_custom 算子（Ascend C）

基于 **Ascend C** 开发的自定义算子 **add_custom**：对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`。

## 1. 算子定义

| 项目 | 规格 |
| --- | --- |
| 算子名称 | `add_custom`（OpType：`AddCustom`，aclnn 接口：`aclnnAddCustom`） |
| 功能描述 | 对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z` |
| 数学公式 | `z = x + y`（`x`、`y`、`z` 均为张量） |
| Shape 形状 | 2 维，`[N2, N1]`（本实现配套 shape 元素总数为 16384，如 `(8, 2048)`） |
| 数据类型 | `float16` |
| 数据格式 | `ND` |
| 输入 | `x`（必填，float16，ND）、`y`（必填，float16，ND） |
| 输出 | `z`（必填，float16，ND，shape 与 `x` 一致） |
| 开发框架 | Ascend C（CANN 自定义算子 DDK 框架） |

## 2. 工程目录结构

```
add_custom/
├── build.sh                        # 编译入口脚本（加载 CANN 环境 + CMake 配置、编译、打包）
├── CMakeLists.txt                  # 工程顶层 CMakeLists（声明算子包）
├── op_host/                        # Host 侧实现
│   ├── CMakeLists.txt              # Host 侧构建文件
│   └── add_custom.cpp              # 算子原型注册（OpDef）、InferShape/InferDataType、Tiling 实现
├── op_kernel/                      # Kernel（核函数）侧实现
│   ├── CMakeLists.txt              # 核函数构建文件
│   ├── add_custom.cpp              # Ascend C 核函数实现（z = x + y）
│   └── add_custom_tiling.h         # Host / Kernel 共享的 Tiling 数据结构
└── scripts/                        # 算子包维护脚本
    ├── install.sh                  # 安装（部署）.run 算子包
    └── uninstall.sh                # 卸载已部署的算子包
```

同级目录 `add_custom_test/` 为端到端验证工程（aclnn 单算子调用 + 结果比对）。

## 3. 实现设计

### 3.1 Kernel 侧（`op_kernel/add_custom.cpp`）

按 Ascend C 矢量编程范式实现 **搬入（CopyIn）→ 计算（Compute）→ 搬出（CopyOut）** 三级流水：

1. **多核并行**：总数据量 `totalLength` 按 `NUM_BLOCKS = 8` 个 AI Core 均分，每个核处理
   `blockLength = totalLength / GetBlockNum()` 个元素，通过
   `SetGlobalBuffer(基址 + blockLength * GetBlockIdx(), blockLength)` 完成各核的 GM 地址切分；
2. **单核双缓冲流水**：`blockLength` 再切分为 `TILE_NUM * BUFFER_NUM = 8 * 2 = 16` 个
   长度 `tileLength = 128`（元素数，编译期常量 `STATIC_TILE_LENGTH`）的数据块；
   通过 `SetFlag` / `WaitFlag`（`V_MTE2`、`MTE2_V`、`V_MTE3`、`MTE3_V` 硬件事件）
   同步 MTE2 搬入、矢量计算 V、MTE3 搬出三条流水线；
3. **计算接口**：`AscendC::Add(zLocal, xLocal, yLocal, tileLength)` 矢量加法指令，
   批量向量化、无标量循环；
4. **内存管理**：`LocalMemAllocator<Hardware::UB>` 一次性申请 UB 本地内存
   （`xLocal` / `yLocal` / `zLocal` 各 128 × 2 字节 = 256 字节/核）。

> `DTYPE_X` / `DTYPE_Y` / `DTYPE_Z` 宏由构建系统依据 Host 原型注册的数据类型自动生成，
> 本工程注册为 `float16`（half），Kernel 代码无需改动类型。

### 3.2 Host 侧（`op_host/add_custom.cpp`）

- **算子原型注册**（`namespace ops`）：`class AddCustom : public OpDef`，声明
  输入 `x`、`y` 与输出 `z` 均为 `DT_FLOAT16` + `FORMAT_ND`，并绑定
  InferShape / InferDataType / Tiling 与目标芯片（`AddConfig`）；
- **Shape 推导**（`InferShape`）：逐元素加法，输出 shape 与输入 `x` 一致（2 维 `[N2, N1]`）；
- **数据类型推导**（`InferDataType`）：输出 dtype 与输入 `x` 一致（float16）；
- **Tiling 实现**（`TilingFunc`）：从输入 shape 取元素总数 `totalLength`，
  写入 `AddCustomTilingData{ totalLength, tileNum = 8 }`，不申请 workspace。

## 4. 编译、部署与验证

### 4.1 前置环境

```bash
# 加载 CANN 环境变量（每个新终端都需要）
source /usr/local/Ascend/cann/set_env.sh
```

依赖：CMake ≥ 3.19、GCC/G++ ≥ 7.5、与 CANN 版本匹配的 Python、Make。

### 4.2 编译（在 `add_custom/` 目录下）

可直接使用编译入口脚本（自动加载 CANN 环境变量）：

```bash
chmod +x build.sh scripts/*.sh   # Linux 环境需设置一次可执行权限
./build.sh                       # 或 ./build.sh clean 清理 build 目录后重编
```

等价于手动执行：

```bash
cmake -S . -B build
cmake --build build --target binary package --parallel 8
```

编译成功后，`build/` 目录下生成 `.run` 格式的算子安装包。

### 4.3 部署

可直接使用安装脚本（自动查找 `build/` 下的 `.run` 包）：

```bash
./scripts/install.sh             # 或显式传路径：./scripts/install.sh build/custom_opp_*.run
```

等价于手动执行：

```bash
./build/custom_opp_*.run
```

安装后算子库部署到 `$ASCEND_OPP_PATH/vendors/customize/` 下（`op_api` / `op_impl` / `scripts` / `version.info`）。
并设置单算子 API 库路径：

```bash
export LD_LIBRARY_PATH=/usr/local/Ascend/cann/opp/vendors/customize/op_api/lib/:${LD_LIBRARY_PATH}
```

如需卸载已部署的算子包，执行 `./scripts/uninstall.sh`（带确认提示，防止误删）。

### 4.4 端到端验证（`add_custom_test/` 目录）

```bash
mkdir -p build && cd build
cmake ../ -DCMAKE_SKIP_RPATH=TRUE
make
cd ..
./output/execute_add_op
```

输出 **`test pass`** 表示端到端流程跑通。

## 5. 关键约束（务必阅读）

1. **Shape 约束**：Kernel 侧断言要求
   `totalLength / NUM_BLOCKS / TILE_NUM / BUFFER_NUM == STATIC_TILE_LENGTH`，
   按默认常量（8 / 8 / 2 / 128），**输入张量元素总数必须为 16384**，
   例如 2D shape `(8, 2048)`、`(16, 1024)`、`(32, 512)` 等（`N2 * N1 = 16384`）。
   如需支持其他规模，请同步调整 Host 侧 `NUM_BLOCKS`/`TILE_NUM` 与 Kernel 侧
   `BUFFER_NUM`/`STATIC_TILE_LENGTH`（4 个常量之积须等于元素总数）。
2. **芯片约束**：`CMakeLists.txt` 中的 `ASCEND_SOC_SERIES` 与 `op_host/add_custom.cpp`
   中的 `AddConfig("ascend910b")` 必须一致，且为实际硬件系列
   （常见取值：`ascend910b` / `ascend910` / `ascend310b` / `ascend310p` 等）。
   本工程默认 `ascend910b`，请按环境修改。
3. **数据类型**：原型仅注册 `DT_FLOAT16`，调用时输入输出必须为 float16。

## 6. 运行失败检查

若输出 `test failed`、`ACL Error` 或动态库 `not found`：

- CANN 环境变量是否已加载（`source /usr/local/Ascend/cann/set_env.sh`）；
- 算子是否已按 4.3 正确部署、`LD_LIBRARY_PATH` 是否包含 `op_api/lib`；
- 调用时的 shape 元素总数是否为 16384（见第 5 节约束）；
- `ASCEND_SOC_SERIES` 与 `AddConfig` 是否与硬件一致。
