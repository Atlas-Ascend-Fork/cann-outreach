# add_custom 自定义算子（Ascend C）

基于 **Ascend C** 编程语言的逐元素加法自定义算子，实现数学公式 `z = x + y`。

## 1. 算子功能

对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`。

| 项目 | 说明 |
| --- | --- |
| 算子名称 / OpType | `add_custom` / `AddCustom` |
| 功能 | 对两个输入张量 `x`、`y` 执行逐元素加法，返回 `z` |
| 数学公式 | `z = x + y` |
| 输入 | `x`、`y`（均为 float16，ND） |
| 输出 | `z`（float16，ND） |
| Shape | 2 维，如 `[N2, N1]`（元素总数 `N2 * N1`） |
| 数据类型 | float16（`DT_FLOAT16` / 设备侧 `half`） |
| 数据格式 | ND |
| 核函数类型 | AIV（纯矢量计算） |

## 2. 适用环境

- **硬件**：昇腾 AI 处理器（默认按 Atlas A2 系列 `ascend910b3` 配置；
  请替换为实际芯片型号，并保证 CMake 的 `ASCEND_SOC_SERIES` 与
  `op_host/add_custom.cpp` 中 `AddConfig` 一致）。
- **软件**：CANN（提供 `npu_op_*` CMake modules 的版本，8.x 及以上）。
- **工具链**：CMake ≥ 3.19.0、GCC/G++（C++17）。
- **环境变量**：已安装 CANN 并激活环境，使 `find_package(ASC)` 可用：
  ```bash
  # 按实际 toolkit 路径调整
  source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
  ```

> **说明**：CANN 自定义算子的完整工程（`config/`、`CMakePresets.json`、`build.sh` 等）
> 会随 CANN 版本与芯片型号变化。本工程采用标准 `npu_op_*` 三层 CMake 结构作为脚手架；
> 若目标 CANN 版本存在差异，可用 `msOpGen` 生成对应版本的标准工程，再把本工程的
> `op_kernel/` 与 `op_host/` 实现代码覆盖进去。

## 3. 目录结构

```
add_custom/
├── CMakeLists.txt            # 顶层构建配置（声明算子包、添加子目录）
├── build.sh                  # 构建入口脚本
├── README.md                 # 本文档
├── op_host/                  # Host 侧实现与 Tiling
│   ├── add_custom.cpp        # TilingFunc + InferShape/InferDataType + OpDef 注册
│   └── CMakeLists.txt        # Host 侧构建（生成 aclnn 代码、编译 Tiling 与 opapi 库）
├── op_kernel/                # 核函数（Kernel）侧实现
│   ├── add_custom.cpp        # Ascend C 矢量算子实现
│   ├── add_custom_tiling.h   # TilingData 结构体（Host 与核函数共用）
│   └── CMakeLists.txt        # 核函数侧构建
└── scripts/                  # 辅助脚本及测试/验证脚本
    ├── test_add_custom.cpp   # aclnn 功能验证程序
    └── build_test.sh         # 编译并运行验证程序
```

## 4. 实现说明

### 4.1 核函数 `op_kernel/add_custom.cpp`
采用 Ascend C **矢量流水 + 双缓冲**（`BUFFER_NUM = 2`）编程范式，`Process()` 中循环执行：

1. **搬入**：`DataCopy` 把第 `i` 块从 Global Memory 搬到 Local Memory；
2. **计算**：调用矢量双目 `Add` 计算 `z = x + y`；
3. **搬出**：`DataCopy` 把 `z` 写回 Global Memory。

搬运与计算之间通过 `SetFlag` / `WaitFlag` 硬件事件同步，实现 GM↔UB 搬运与 UB 内计算的重叠。

### 4.2 数据并行切分（Tiling）
两级切分，切分参数由 Host 侧 `TilingFunc` 计算并写入 `AddCustomTilingData`：

- **核间（Block）**：整体数据按 `NUM_BLOCKS = 8` 个 AICore 均分，单核处理
  `blockLength = totalLength / GetBlockNum()` 个元素，起始偏移 `blockLength * GetBlockIdx()`；
- **核内（Tile）**：单核数据按 `TILE_NUM(8) * BUFFER_NUM(2)` 个块循环，
  每块 `STATIC_TILE_LENGTH = 128` 个元素。

以 `[2, 8192]`（16384 元素）为例：`blockLength = 16384 / 8 = 2048`，
`tileLength = 2048 / 8 / 2 = 128`，单核循环 `8 * 2 = 16` 次，每次处理 128 个元素。

> 核函数入口参数顺序固定为「输入、输出、workspace、tiling」：
> `add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)`。
> Host 侧通过 `context->GetTilingData<AddCustomTilingData>()` 写字段，
> 核函数侧通过 `REGISTER_TILING_DEFAULT` + `GET_TILING_DATA` 读取。

### 4.3 Host 侧 `op_host/add_custom.cpp`
- `TilingFunc`：读取输入 `x` 的总元素数，`SetSimdNumBlocks(NUM_BLOCKS)`，写入
  `totalLength` / `tileNum`，workspace 置 0；
- `InferShape`：输出 `z` 的 shape 跟随输入 `x`（逐元素运算不改变形状）；
- `InferDataType`：输出 `z` 的 dtype 跟随输入 `x`；
- `class AddCustom : public OpDef`：声明输入 `x`/`y`、输出 `z`（均为 float16 / ND），
  关联 Tiling 与推导函数，并 `OP_ADD(AddCustom)` 注册。

## 5. 编译命令

> 前置：已激活 CANN 环境（见第 2 节）。

```bash
cd add_custom

# 方式一：使用构建入口脚本（推荐）
bash build.sh

# 方式二：手动执行等价 CMake 命令
cmake -S . -B build -DASCEND_SOC_SERIES=ascend910b3
cmake --build build --target binary package --parallel 8
```

编译成功后，`build/` 目录下生成 `.run` 格式的算子安装包（`custom_opp_*.run`）。

### 部署

```bash
# 将编译产物安装到 CANN 目录（部署到 $ASCEND_OPP_PATH/vendors/customize/）
./build/custom_opp_*.run
```

部署完成后，单算子 API 头文件（`aclnn_add_custom.h`）与动态库（`libcust_opapi.so`）
位于 `$ASCEND_OPP_PATH/vendors/customize/op_api/` 下。

## 6. 验证方法

功能验证脚本位于 `scripts/`。在**已编译并部署算子包**后执行：

```bash
cd add_custom
bash scripts/build_test.sh          # 默认 shape [2, 8192]
# 或指定 shape：
bash scripts/build_test.sh 16 1024  # 需满足 Tiling 对齐约束，见下
```

验证程序 `scripts/test_add_custom.cpp` 的流程：

1. 初始化 ACL、设置设备、创建 stream；
2. 生成 float16 输入 `x`、`y`（shape `[N2, N1]`）并拷贝到 Device；
3. 调用 `aclnnAddCustomGetWorkspaceSize` 计算 workspace 并获取 executor；
4. 调用 `aclnnAddCustomExecute` 执行核函数；
5. 将 `z` 拷回 Host，与 CPU 参考结果 `x + y` 逐元素比较（float16 精度下允许 `1e-2` 误差）；
6. 全部一致打印 `PASS`（退出码 0），否则打印 `FAIL`（退出码 1）。

### Tiling 对齐约束
核函数为「基础版」，`totalLength` 需满足：
```
totalLength / NUM_BLOCKS(8) / TILE_NUM(8) / BUFFER_NUM(2) == STATIC_TILE_LENGTH(128)
```
即 `totalLength` 需等于 `16384`（例如 `[2, 8192]`、`[16, 1024]`、`[256, 64]`）。
自定义 `N2 * N1` 不满足该约束时，可能触发核函数断言。

## 7. 关键假设与限制（当前为「基础版」）

1. **对齐假设**：`totalLength` 需被 `NUM_BLOCKS * TILE_NUM * BUFFER_NUM` 整除，
   且每块长度满足向量搬运对齐要求；基础版未做非对齐（unalign）尾部处理。
2. **单分支**：未使用 `TilingKey` 多分支；如需按 shape/dtype 选择不同核实现，
   可引入多分支策略（`SetTilingKey` + `TILING_KEY_IS`）。
3. **芯片型号**：`op_host/add_custom.cpp` 中 `AddConfig("ascend910b3")` 与
   `build.sh` / `CMakeLists.txt` 的 `ASCEND_SOC_SERIES` 需替换为实际芯片型号。
4. **workspace**：本算子未使用需要系统 workspace 的高阶 API，故 workspace 设为 0。

## 8. 可扩展方向

- **多数据类型**：在原型中为输入输出增加 `DataType`/`Format` 组合（如 `DT_FLOAT`、
  `DT_INT32`），核函数中改用 `DTYPE_X`/`DTYPE_Y`/`DTYPE_Z` 宏使其随原型自动适配。
- **非对齐 shape**：在 `AddCustomTilingData` 中增加 `tailNum` / `alignNum` 等字段处理尾块。
- **多分支 / 多模板**：依据运行条件用 `TilingKey` 或 TPL/SEL 模板选择不同核实现。

## 9. 常见问题

- **`find_package(ASC)` 失败**：确认已 `source set_env.sh`，且 CANN 版本提供
  `npu_op_*` CMake modules。
- **`AddConfig` 与 `ASCEND_SOC_SERIES` 不一致导致编译/运行失败**：二者取值必须一致。
- **核函数断言 `runtime tileLength must match template tileLength`**：输入 shape 不满足
  第 6 节的 Tiling 对齐约束，请调整 `N2 * N1` 或 `NUM_BLOCKS`/`TILE_NUM`/`STATIC_TILE_LENGTH`。
