# add_custom 算子（AscendC 自定义算子）

对两个输入张量 `x`、`y` 执行**逐元素加法**，返回结果张量 `z`。

- **算子名称**：`add_custom`（op type：`AddCustom`）
- **数学公式**：`z = x + y`
- **数据类型**：`float16`（fp16）
- **张量形状**：2 维 `[N2, N1]`
- **数据格式**：`ND`
- **编程语言**：Ascend C（CANN 工程化自定义算子）

## 算子规格

| 名称 | 方向 | 数据类型 | 形状 | 格式 |
| ---- | ---- | -------- | ---- | ---- |
| x    | 输入 | float16  | [N2, N1] | ND |
| y    | 输入 | float16  | [N2, N1] | ND |
| z    | 输出 | float16  | [N2, N1] | ND |

> `z` 的形状与 `x` 相同（Host 侧 `InferShape` 将 `zShape = xShape`），
> 数据类型与 `x` 相同（`InferDataType` 将输出类型设为输入 0 的类型）。

## 工程结构

```
add_custom/
├── CMakeLists.txt              # 顶层：声明算子包（npu_op_define）
├── build.sh                    # 构建脚本（构建后自动调用 scripts/pack.sh 打包）
├── README.md
├── op_host/                    # Host 侧（主机端）
│   ├── CMakeLists.txt
│   └── add_custom.cpp          # 算子原型注册(OpDef) + InferShape/InferDataType + Tiling
├── op_kernel/                  # Kernel 侧（设备端，AscendC 实现）
│   ├── CMakeLists.txt
│   ├── add_custom.cpp          # 算子核函数实现
│   └── add_custom_tiling.h     # TilingData 结构（Host / Kernel 共享）
└── scripts/                    # 打包 / 构建信息脚本
    ├── build_info.sh           # 版本 / 构建信息（被 build.sh、pack.sh 引用）
    └── pack.sh                 # 算子打包脚本（生成 .tgz 算子包）
```

## 核心实现说明

### Kernel 侧（`op_kernel/add_custom.cpp`）

采用**矢量（Vector）算子三级流水**编程范式，通过 `TPipe` + `TQue` 队列 +
`GlobalTensor` / `LocalTensor` 完成数据搬运与流水同步：

1. **CopyIn**：`DataCopy` 将 `x`、`y` 从 Global Memory 搬入 UB（Unified Buffer）队列；
2. **Compute**：调用 AscendC `Add` 接口执行 `z = x + y`；
3. **CopyOut**：`DataCopy` 将结果 `z` 从 UB 队列搬出到 Global Memory。

- 双缓冲（`BUFFER_NUM = 2`）使搬运与计算重叠，提升 AICore 利用率；
- 多核切分：将 2D 张量视为连续元素序列（总长 `totalLength = N2 * N1`），
  在 `GetBlockNum()` 个 AICore 间一维均分（`SetGlobalBuffer` 按核下标偏移），
  每核再切分为 `tileNum * BUFFER_NUM` 个 tile 顺序处理。

### Host 侧（`op_host/add_custom.cpp`）

- **Tiling 函数**（`optiling::TilingFunc`）：读取输入 0 的 `totalLength`，
  设置参与计算的 AICore 数量（`NUM_BLOCKS`）与每核分块数（`TILE_NUM`），
  写入 `AddCustomTilingData` 供 Kernel 侧 `GET_TILING_DATA` 读取；
- **`InferShape` / `InferDataType`**：推导输出 `z` 的形状与数据类型；
- **算子原型注册**（`ops::AddCustom` + `OP_ADD`）：声明输入输出、数据类型、
  格式，并绑定 AICore Tiling 与硬件配置。

## 编译

本算子基于 CANN 的工程化自定义算子开发模式，构建依赖 CANN 环境。

1. **准备 CANN 环境**：安装 CANN 并设置环境变量
   ```bash
   source /usr/local/Ascend/ascend-toolkit/set_env.sh   # 替换为实际 CANN 安装路径
   ```
2. **执行构建**
   ```bash
   cd add_custom
   ./build.sh build ascend910b      # [构建目录] [目标硬件系列] [NO_PACK]
   ```
   `build.sh` 内部执行 `cmake -DASCEND_SOC_SERIES=<系列> .. && make`，
   构建成功后自动调用 `scripts/pack.sh` 生成算子包 `add_custom_op_1.0.0.tgz`。
3. **（可选）单独打包 / 跳过打包**
   ```bash
   ./scripts/pack.sh build         # 单独打包已有构建产物
   ./build.sh build ascend910b 1   # 仅构建、不打包（NO_PACK=1）
   ```

> `npu_op_*` CMake 接口由 CANN 软件包以 CMake modules 形式提供，
> 完整参数以所用 CANN 版本的《Ascend C 算子开发指南》为准；
> 若版本接口签名不同，请据此微调 `CMakeLists.txt`（核心 AscendC 源码不受影响）。

## 数据规模约束

Kernel 侧切分公式为：
```
blockLength = totalLength / GetBlockNum()
tileLength  = blockLength / TILE_NUM / BUFFER_NUM
```
上述除法要求整除，且 `tileLength` 需满足对齐要求。以默认配置
`NUM_BLOCKS = 8`、`TILE_NUM = 8`、`BUFFER_NUM = 2`（分母共 128）为例，
建议 `totalLength`（= `N2 * N1`）取 **128 的整数倍**。如需其他规模，
可同步调整 `op_host` 中的 `NUM_BLOCKS` / `TILE_NUM` 与 Kernel 的 `BUFFER_NUM`。

## 关键配置项（按需修改）

| 位置 | 项 | 说明 |
| ---- | -- | ---- |
| `op_host/add_custom.cpp` | `NUM_BLOCKS` | 参与计算的 AICore 数量 |
| `op_host/add_custom.cpp` | `TILE_NUM` | 每核分块个数 |
| `op_host/add_custom.cpp` | `AddConfig("ascend910b")` | 目标硬件系列，需与 CMake `ASCEND_SOC_SERIES` 一致 |
| `op_kernel/add_custom.cpp` | `BUFFER_NUM` | 双缓冲数 |
| `op_kernel/add_custom.cpp` | `DTYPE_X/Y/Z` | 数据类型宏（float16 → `half`，由构建系统生成，已提供 fallback） |

## 调用（概念示例）

算子注册进 CANN 后，可通过其 aclnn 两段式接口调用（接口由 CANN 依据原型自动生成，
命名以实际生成结果为准）：

```cpp
// 1. 计算 workspace 大小并创建 workspace
aclnnStatus ret = aclnnAddCustomGetWorkspaceSize(x, y, z, &workspaceSize, &workspace);
// 2. 执行算子
ret = aclnnAddCustom(workspace, workspaceSize, stream, x, y, z);
```

> 实际接口名 / 参数以 CANN 依据算子原型自动生成的 aclnn 代码为准。
