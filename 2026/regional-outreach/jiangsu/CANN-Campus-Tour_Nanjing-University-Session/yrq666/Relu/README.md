# Relu 自定义算子（Ascend C）

基于 **Ascend C 框架**开发的 ReLU（Rectified Linear Unit，线性整流）自定义算子。

## 1. 算子规格

| 项目 | 说明 |
| :--- | :--- |
| 算子名称 | `Relu` |
| 算子语义 | `y = max(0, x)`，逐元素线性整流 |
| 输入 / 输出 | 1 个输入 `x`，1 个输出 `y` |
| 形状 (Shape) | 4 维，如 `[N4, N3, N2, N1]`（逐元素算子，Tiling 以总元素数为一维切分依据，对 4D 及任意秩均成立） |
| 数据类型 | `float16`（`DT_FLOAT16` / `half`） |
| 数据格式 | `ND`（`FORMAT_ND`） |
| 开发框架 | Ascend C（昇腾 AI Core 核函数 + Host 侧 Tiling / 原型注册） |

> 由于 ReLU 是逐元素运算，4D 形状 `[N4, N3, N2, N1]` 在 Tiling 阶段被展平为总元素数
> `totalLength = N4 * N3 * N2 * N1` 后按“总元素数”做多核/分块切分，Kernel 侧不感知维度，
> 因此该实现对 4D（及任意秩）ND 张量天然成立。

## 2. 工程结构

```
Relu
├── CMakeLists.txt              # 顶层算子包定义（npu_op_package，RUN 包形态）
├── build.sh                    # 一键编译：./build.sh <AI处理器系列>
├── README.md                   # 完整说明（规格/编译/部署/验证/注意事项）
├── op_host/
│   ├── CMakeLists.txt          # aclnn 代码生成 + 原型/Tiling 库编译
│   └── relu.cpp                # OpDef 原型注册 + InferShape + InferDataType + Tiling 函数
├── op_kernel/
│   ├── CMakeLists.txt          # 核函数编译（OP_TYPE Relu）
│   ├── relu_tiling.h           # Host/Kernel 共享 TilingData（totalLength / tileNum）
│   └── relu.cpp                # AscendC 核函数：CopyIn→Compute→CopyOut 双缓冲流水线
└── examples/
    ├── CMakeLists.txt          # 示例独立工程（依赖已安装的算子包）
    └── test_aclnn_relu.cpp     # aclnn 两段式调用 + 4D 数据逐元素校验
```

## 3. 环境要求

| 依赖 | 说明 |
| :--- | :--- |
| 操作系统 | Linux（昇腾 NPU 编译/运行环境） |
| CANN | 已安装 ascend-toolkit（本示例按 CANN 8.x/9.x 的 `npu_op_*` 工程化开发方式编写，要求 `cmake >= 3.19`） |
| AI 处理器 | 支持 `float16` + Vector 计算的产品系列（如 Atlas A2/A3 系列、Atlas 200I/500 A2 等，以所装 CANN 支持范围为准） |
| 环境设置 | 编译/运行前执行 `source /usr/local/Ascend/ascend-toolkit/set_env.sh` |

> 核函数二进制需按目标 AI 处理器系列（SOC）编译。占位符 `ascendxxx` 必须替换为实际系列名。

## 4. 编译

```bash
cd Relu
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 方式一：一键脚本（将 ascendxxx 替换为你的系列，如 Ascend910B）
./build.sh Ascend910B

# 方式二：手动 CMake
cmake -S . -B build -DASCEND_SOC_SERIES=Ascend910B
cmake --build build --target binary package --parallel 8
```

编译产物为算子 run 安装包：`build/custom_opp_*.run`。

**注意**：`ASCEND_SOC_SERIES`（CMake）与 `op_host/relu.cpp` 中 `AddConfig("ascendxxx")` 两处必须一致，否则 Tiling 无法匹配对应系列实现。

## 5. 部署

```bash
# 安装算子包（部署到 $ASCEND_OPP_PATH/vendors/customize/ 下）
./build/custom_opp_*.run

# 设置单算子 API 库路径
export LD_LIBRARY_PATH=$ASCEND_OPP_PATH/vendors/customize/op_api/lib/:$LD_LIBRARY_PATH
```

部署后目录：

```
$ASCEND_OPP_PATH/vendors/customize
├── op_api      # aclnn_relu.h / libcust_opapi.so
├── op_impl     # 核函数二进制 (.o) / Tiling 库
├── scripts
└── version.info
```

## 6. 运行验证（aclnn 单算子调用）

```bash
cd Relu/examples
cmake -S . -B build
cmake --build build
./build/test_aclnn_relu
```

示例构造 4D `[2, 2, 4, 4096]`、`float16`、`ND` 输入（取值 `[-1, 1)`），通过
`aclnnReluGetWorkspaceSize` + `aclnnRelu` 两段式调用算子，逐元素校验 `y == max(0, x)`，
全部一致时输出 `[PASS]` 并以退出码 0 结束。

## 7. 关键实现说明

### 7.1 Host 侧 Tiling（`op_host/relu.cpp`）

- `totalLength = GetInputShape(0)->GetOriginShape().GetShapeSize()`，取输入总元素数（支持 4D）。
- 启动核数 `blockDim = min(物理 AIV 核数, NUM_BLOCKS_DEFAULT, totalLength)`，并向下取能整除
  `totalLength` 的最大值，保证每核长度 `blockLength = totalLength / blockDim` 为整数。
- 分块数 `tileNum`（≤ `TILE_NUM`）选取能整除 `blockLength / BUFFER_NUM` 的最大值，保证 Kernel 侧
  单块长度 `tileLength = blockLength / tileNum / BUFFER_NUM` 为整数。
- 纯 Vector 算子，通过 `SetSimdNumBlocks` 设置启动核数；逐元素运算无额外 workspace。

### 7.2 Kernel 侧（`op_kernel/relu.cpp`）

- 三段式流水线：`CopyIn`（GM→UB，`DataCopy`）→ `Compute`（`AscendC::Relu(yLocal, xLocal, tileLength)`）
  → `CopyOut`（UB→GM，`DataCopy`），`BUFFER_NUM = 2` 双缓冲。
- 多核切分：`blockLength = totalLength / GetBlockNum()`，按 `GetBlockIdx()` 偏移每核 GM 起始地址。
- 核心计算使用 Ascend C 基础 API `AscendC::Relu`（`dst[i] = (src[i] < 0) ? 0 : src[i]`，支持 `half`）。
- TilingData 通过 `REGISTER_TILING_DEFAULT` / `GET_TILING_DATA` 在 Kernel 侧反序列化。

### 7.3 算子原型注册（`op_host/relu.cpp`）

- `OpDef` 声明输入 `x`、输出 `y` 均为 `DT_FLOAT16` + `FORMAT_ND`，必选参数。
- `InferShape`：输出 shape = 输入 shape；`InferDataType`：输出 dtype = 输入 dtype。
- `AICore().SetTiling(optiling::TilingFunc).AddConfig("ascendxxx")` 关联 Tiling 并声明支持系列。

## 8. 注意事项 / 常见问题

- **占位符替换**：`ascendxxx` 出现在 `CMakeLists.txt` 与 `op_host/relu.cpp` 两处，均需替换为实际
  AI 处理器系列，且保持一致。
- **版本差异**：本示例使用 CANN 8.x/9.x 的 `npu_op_*` CMake 接口、`REGISTER_TILING_DEFAULT` /
  `GET_TILING_DATA` 宏、`GetTilingData<T>()` 模板接口与 `TPosition` 队列位置枚举。若使用更早期
  CANN（如 8.0.RC1），可能需改用 `QuePosition`、`BEGIN_TILING_DATA_DEF` / `SaveToBuffer` 等旧写法，
  并以你所装 CANN 版本的官方示例为准。
- **整除约束**：Tiling 已对 `blockDim` / `tileNum` 做整除收敛，绝大多数 shape 可直接运行；
  对总元素数无法被 `blockDim * BUFFER_NUM` 整除的极端小 shape，建议增大 shape 或在 Tiling 中
  增加“末块补齐”逻辑。
- **精度**：`float16` 下 ReLU 仅做符号判断与置零，无舍入，可精确比较。
- **仅 Vector 路径**：本实现走 AI Core 的 Vector 单元（`AIV`）；若目标产品为 Cube 主导的
  分离架构且需极致性能，可另行评估 Cube/融合路径。

## 9. 参考

- 昇腾社区《Ascend C 算子开发》自定义算子开发 / aclnn 算子开发教程（`op_host` / `op_kernel` 工程化方式）。
- Ascend C 基础 API：Vector 计算 · 单目指令 `Relu`。
- CANN 算子工程 CMake 函数参考（`npu_op_package` / `npu_op_code_gen` / `npu_op_library` /
  `npu_op_kernel_sources` / `npu_op_kernel_library` / `npu_op_package_add`）。
