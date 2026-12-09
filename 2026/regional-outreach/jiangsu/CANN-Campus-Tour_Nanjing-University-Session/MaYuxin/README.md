# add_custom 算子

基于 **Ascend C** 实现的自定义算子，对两个输入张量 `x`、`y` 执行逐元素加法。

## 1. 算子规格

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom`（OpType：`AddCustom`） |
| 数学公式 | `z = x + y`（逐元素） |
| 输入 / 输出 | `x`、`y`（输入），`z`（输出） |
| Shape | 2 维 `[N2, N1]`，输出 shape 与输入一致 |
| 数据类型 | `float16` |
| 数据格式 | `ND` |

## 2. 目录结构

```
add_custom/
├── CMakeLists.txt              # 工程顶层 CMakeLists
├── CMakePresets.json           # 编译配置项
├── build.sh                    # 编译入口脚本
├── op_host/                    # Host 侧实现
│   ├── CMakeLists.txt
│   ├── add_custom.cpp          # 算子原型注册 + Shape 推导 + Tiling 实现
│   └── add_custom_tiling.h     # Tiling 数据结构定义（Host/Kernel 共用）
├── op_kernel/                  # Kernel 侧实现
│   ├── CMakeLists.txt
│   └── add_custom.cpp          # 核函数实现（Ascend C）
└── example/
    └── test_add_custom.cpp     # aclnn 单算子调用示例
```

## 3. 实现说明

### 3.1 Kernel 侧（`op_kernel/add_custom.cpp`）

采用 **多核并行 + 双缓冲三级流水**（CopyIn → Compute → CopyOut）：

1. **多核切分**：`totalLength` 个元素按 `coreNum` 个核平均划分，每核处理
   `blockLength = totalLength / coreNum` 个元素。通过 `GetBlockIdx()` 计算本核的全局数据偏移。
2. **核内切块**：每核数据按固定块大小 `tileSize`（32 的倍数）切分为 `tileNum` 块。
3. **双缓冲流水**：`BUFFER_NUM = 2`，借助队列的 `EnQue` / `DeQue` 让「搬入 / 计算 / 搬出」重叠。
4. **尾块处理**：最后一块大小 `curSize = blockLength - (tileNum-1) * tileSize`（`<= tileSize`），
   每块按实际大小 `curSize` 执行 `DataCopy` 与 `Add`，**任意形状均不越界、不丢数据**。

核心计算调用 Ascend C 矢量接口 `Add(zLocal, xLocal, yLocal, size)` 完成 `z = x + y`。

### 3.2 Host 侧（`op_host/add_custom.cpp`）

- **原型注册**：声明输入 `x`、`y` 与输出 `z` 均为 `DT_FLOAT16` / `FORMAT_ND`，并注册 Tiling 函数。
- **Shape 推导**：`InferShape` 将输出 shape 置为输入 `x` 的 shape。
- **Tiling**：`TilingFunc` 依据输入总元素数计算 `coreNum`、`tileSize`、`tileNum`：
  - `coreNum`：取 `totalLength` 的因子（`<= MAX_CORE_NUM = 48`），尽量大以提升并行度；
  - `tileSize`：32 的倍数，限制在 `[32, 2048]`，兼顾流水重叠与 UB 占用；
  - `tileNum`：`ceil(blockLength / tileSize)`（向上取整以容纳尾块）。

## 4. 编译与部署

> 编译需在安装了 **CANN** 的 Linux 环境（Atlas 训练/推理服务器）中完成。
> 本 Windows 工作目录仅用于交付源码，无法直接编译。

```bash
# 1. 配置 CANN 环境变量（路径按实际安装位置调整）
source /usr/local/Ascend/cann/set_env.sh

# 2. 编译并打包（默认 ascend910b / customize）
./build.sh

# 或使用 cmake 直连
cmake -S . -B build -DASCEND_SOC_SERIES=ascend910b -Dvendor_name=customize
cmake --build build --target binary package --parallel 8

# 3. 安装生成的算子包（形如 custom_opp_customize_linux-*.run）
cd build && ./custom_opp_*.run --install-path=/usr/local/Ascend/cann/opp/v{cann_version}
```

编译成功后，`build/` 目录下生成自定义算子安装包（`*.run`），内含 Tiling 库、aclnn API 库与 Kernel 二进制。

## 5. 调用方式

### 5.1 aclnn 单算子调用

编译工程后，`npu_op_code_gen` 会自动生成 `aclnnAddCustom.h`（含 `aclnnAddCustom` /
`aclnnAddCustomGetWorkspaceSize`）。调用流程参考 `example/test_add_custom.cpp`：

1. 初始化 acl，申请 Host / Device 内存并拷贝输入；
2. 由 device 指针与 shape 创建 `aclnnTensor`（`ACL_FLOAT16` / ND）；
3. 调用 `aclnnAddCustomGetWorkspaceSize` 申请 workspace；
4. 调用 `aclnnAddCustom` 在指定 stream 上执行；
5. 回传结果并校验。

### 5.2 入图调用

编译产物中的 `cust_op_proto`（GRAPH 原型库）支持将 `AddCustom` 作为节点插入计算图
（如 ms / ATC 图）。

## 6. 适配说明（按实际环境调整）

- **AI 处理器型号**：默认 `ascend910b`（Atlas A2）。若使用 A3（`ascend910_93`）、
  推理卡（`ascend310p3`）等，需同步修改：
  - `CMakeLists.txt` / `CMakePresets.json` / `build.sh` 中的 `ASCEND_SOC_SERIES`；
  - `op_host/add_custom.cpp` 中 `AICore().AddConfig("...")` 声明的型号。
- **CANN 版本差异**：部分 CANN 版本 API 略有差异，常见需要微调处：
  - 队列位置枚举：`QuePosition::VECIN/VECOUT`（旧版本为 `TPosition::VECIN/VECOUT`）；
  - `InferShape` 的 `GetInputShape/GetOutputShape` 返回类型（指针 vs 引用）；
  - Kernel 侧 `GET_TILING_DATA` 宏所在头文件。
  若编译报「找不到宏/类型」，按上述方向在对应版本头文件中确认即可。
- **数据类型扩展**：当前按规格仅支持 `float16`。如需支持 `float32`/`int32`，
  将 Kernel 中 `half` 改为模板类型并在原型注册中放开对应 `DataType` 即可。

## 7. 验证

部署后可用 `example/test_add_custom.cpp` 做端到端精度验证：
构造 `x`、`y`，执行 `add_custom`，将 `z` 与 CPU 侧 `x + y` 的 golden 结果逐元素比对。
