# add_custom 算子开发（Ascend C）

## 一、算子定义

| 项目 | 说明 |
| --- | --- |
| 算子名称（OpType） | `AddCustom`（核函数名 `add_custom`） |
| 功能描述 | 对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z` |
| 数学公式 | `z = x + y`（逐元素，元素个数 `N2 * N1`） |
| Shape | 2 维 `[N2, N1]`，输入与输出 shape 相同 |
| 数据类型 | `float16`（kernel 侧类型 `half`） |
| 数据格式 | `ND`（N 维非连续，D 维连续，内存按行连续） |
| 目标平台 | 昇腾 AI 处理器（Ascend C / ccec 编译器） |

| 方向 | 名称 | shape | 数据类型 | 格式 |
| --- | --- | --- | --- | --- |
| 输入 | `x` | `[N2, N1]` | float16 | ND |
| 输入 | `y` | `[N2, N1]` | float16 | ND |
| 输出 | `z` | `[N2, N1]` | float16 | ND |

算子原型定义见 `add_custom.json`（msopgen 生成工程的输入文件）。

## 二、工程结构

```
.
├── add_custom.json          # 算子原型定义（msopgen 输入 / 框架侧算子描述）
├── build.sh                 # 编译入口脚本（标准模板）
├── CMakeLists.txt           # 顶层 CMake（标准模板）
├── CMakePresets.json        # 编译配置（计算单元、CANN 路径等）
├── cmake/
│   └── config.cmake         # 编译配置
├── scripts/
│   ├── install.sh           # 算子包安装脚本（.run 包内调用）
│   └── upgrade.sh           # 算子包升级脚本（.run 包内调用）
├── op_host/                 # Host 侧实现
│   ├── add_custom.cpp       # 算子原型注册、Shape 推导、DataType 推导、Tiling 实现
│   ├── add_custom_tiling.h  # Tiling 数据结构（Host/Kernel 共用）
│   └── CMakeLists.txt
├── op_kernel/               # Kernel 侧实现（运行于 AI Core）
│   ├── add_custom.cpp       # Ascend C 核函数（核心实现）
│   └── CMakeLists.txt
└── README.md
```

**说明**：完整的自定义算子工程还包含由 CANN 模板/msopgen 生成的组件
（`cmake/func.cmake`、`cmake/intf.cmake`、`cmake/makeself.cmake`、`cmake/util/`、
`framework/`、`custom.proto`）。编译前请从 CANN 安装目录的模板路径

```
${ASCEND_HOME_PATH}/tools/msopgen/template/operator_demo_projects/ascendc_operator_sample
```

拷贝这些组件到本工程（或用 `msopgen gen` 重新生成工程骨架，再覆盖本工程的
`op_host/`、`op_kernel/`、`add_custom.json` 等手写文件）。本工程的编译脚本、
CMake 配置与官方样例 `ascend/samples` 的 `AddCustomSample` 保持一致。

## 三、设计与实现方案

### 3.1 总体数据流

计算在 AI Core 的矢量核（AIV，Vector 核）上完成：

```
Global Memory (GM)              Local Memory (UB)
x  ── DataCopy ──────────────>  xLocal ─┐
                                        ├─ AscendC::Add ──> zLocal ── DataCopy ──>  z
y  ── DataCopy ──────────────>  yLocal ─┘
```

即：用 `DataCopy` 把输入从 GM 搬到 UB，在 UB 上用矢量加法指令完成 `z = x + y`，
再用 `DataCopy` 把结果搬回 GM。

### 3.2 Tiling 策略（三级并行）

1. **多核并行**：总长度 `totalLength = N2 * N1` 平均分配到 `blockDim = 8` 个
   AI Core，每核负责 `blockLength = totalLength / 8` 个元素
   （通过 `GetBlockIdx()` 定位各自的数据段）；
2. **单核分块**：每核数据再切分为 `TILE_NUM = 8` 块；开启双缓冲
   （`BUFFER_NUM = 2`）后实际循环 `8 * 2 = 16` 次，每块
   `tileLength = totalLength / 128` 个元素；
3. **三级流水**：`CopyIn`（MTE2 搬入）→ `Compute`（矢量加法）→ `CopyOut`
   （MTE2 搬出）在 `TQue` 队列调度下流水并行，搬运与计算重叠。

以 shape `[4, 2048]` 为例：`totalLength = 8192`，每核 `1024` 个元素，
每块 `64` 个元素（64 × 2B = 128B，满足 MTE2 对齐要求）。

### 3.3 ND 格式说明

ND 格式中 N1 维（D 维）为内存连续维，`[N2, N1]` 张量在 GM 上就是一段
`N2 * N1` 个元素的连续内存，逐元素加法无需格式转换或按行特殊处理，
因此 kernel 将其视为一维数组处理。

### 3.4 使用的 Ascend C 主要接口

| 接口 | 用途 |
| --- | --- |
| `DataCopy` | GM ↔ UB 数据搬运（MTE2 引擎） |
| `Add` | 矢量加法计算 `z = x + y` |
| `TPipe` / `TQue` | UB 内存管理、队列调度与同步 |
| `AllocTensor` / `FreeTensor` | UB 张量申请与释放 |
| `EnQue` / `DeQue` | 队列入队/出队（搬运-计算生产者/消费者同步） |
| `GetBlockIdx` / `GetBlockNum` | 获取核索引/核数（多核并行切分） |
| `GlobalTensor` / `LocalTensor` | GM / UB 张量对象 |
| `GET_TILING_DATA` | 读取 Host 侧传入的 Tiling 参数 |

### 3.5 Shape 约束

Kernel 侧按严格 Tiling 处理（每核固定处理 `totalLength / blockDim` 个元素，
未编写尾部剩余分支），因此 shape 需满足：

- `totalLength = N2 * N1` 能被 `blockDim(8) * TILE_NUM(8) * BUFFER_NUM(2) = 128` 整除；
- 单块长度 `totalLength / 128` 为 64 的整数倍（float16 下 MTE2 搬运的 128B 对齐要求）。

满足约束的示例：`[4, 2048]`、`[2, 4096]`、`[N2, 8192]`（任意 N2）。
若需支持任意 shape，可在 Host 侧 Tiling 中减小 `BLOCK_DIM`/`TILE_NUM`
并相应调整，或在 Kernel 侧为尾部不足一块的数据增加剩余处理分支
（配合 `DataCopyPad` 使用）。

## 四、编译、部署与验证

### 4.1 环境要求

- Linux 系统（aarch64 / x86_64），配套昇腾硬件
  （如 Atlas A2 训练系列、Atlas 300I Duo 等）；
- 已安装 CANN（toolkit 包），并执行 `source set_env.sh` 配置环境变量；
- CMake ≥ 3.19、Python 3。

### 4.2 编译部署步骤

1. 按第二节说明补齐 CANN 模板组件（`cmake/` 其余文件、`framework/`、
   `scripts/`、`custom.proto`）；
2. 修改 `CMakePresets.json`：
   - `ASCEND_CANN_PACKAGE_PATH` 改为 CANN 包实际安装路径；
   - `ASCEND_COMPUTE_UNIT` 改为实际卡型，如 `ascend910b`；
3. 执行编译，生成算子安装包：

   ```bash
   bash build.sh
   # build_out 下生成 custom_opp_<系统>_<架构>.run
   ```

4. 安装算子包：

   ```bash
   ./build_out/custom_opp_*.run
   ```

### 4.3 正确性验证

- **aclnn 调用**：参考官方样例的 `AclNNInvocation` 测试——用 ACL 申请设备
  内存、生成 float16 输入 `x`、`y`，调用 `aclnnAddCustom` 得到 `z`，
  与 CPU 侧计算的 golden（`z[i] = x[i] + y[i]`）逐元素比对；
- **msopst 测试**（若按完整工程生成 testcase）：

  ```bash
  ./msopst run -i Wkv_case.json -soc <SocVersion> -out output_dir
  ```

- **Kernel 直调**（CPU 仿真）：`op_kernel/add_custom.cpp` 提供了
  `add_custom_do` 直调接口，可在 CPU 仿真模式下先验证核函数逻辑。

## 五、参考

- 官方样例：`ascend/samples` 仓库
  `operator/ascendc/tutorials/AddCustomSample`（本工程核心文件与其保持一致）；
- CANN 官方文档：《Ascend C 算子开发——Add 自定义算子开发》
  （含 Tiling 设计、核函数开发与 Host 侧调用验证的完整说明）。
