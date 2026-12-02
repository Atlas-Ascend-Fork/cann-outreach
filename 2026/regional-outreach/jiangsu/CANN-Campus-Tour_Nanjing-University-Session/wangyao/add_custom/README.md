# add_custom 算子工程（Ascend C）

## 一、算子功能

`add_custom` 是基于 **Ascend C** 编程语言实现的自定义算子，对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`：

\[
z = x + y
\]

| 项目 | 说明 |
| --- | --- |
| 算子名（OpType） | `AddCustom`，Kernel 入口函数名 `add_custom` |
| 输入 | `x`：张量，float16，ND，形状 `[N2, N1]` |
| 输入 | `y`：张量，float16，ND，形状 `[N2, N1]`，与 `x` 形状一致 |
| 输出 | `z`：张量，float16，ND，形状 `[N2, N1]`，`z = x + y` |
| 维度 | 固定 2 维，`N2`、`N1` 为正整数 |
| 数据排布 | ND（行优先连续存放），Kernel 内部按 `N2 * N1` 个连续元素处理 |
| 计算类型 | 逐元素（element-wise），无广播、无标量参与 |

约束与特性：

- 仅支持 `float16`（`half`）与 `ND` 格式；`x`、`y`、`z` 三者数据类型与形状必须一致。
- 总元素数 `N2 * N1` 不要求是 32B 的整数倍：主体数据按 32B（16 个 fp16 元素）对齐切块使用 `DataCopy` 搬移，末尾不足 32B 的尾块使用 `DataCopyPad` 搬移，任意合法 shape 均可正确计算。
- 支持多核并行：Host 侧按 AI Vector 核数切分数据，每个核负责一段按 32B 对齐的连续区间。

## 二、适用环境

| 项目 | 要求 |
| --- | --- |
| 操作系统 | Linux（x86_64 / aarch64） |
| 硬件 | Ascend 910B（`ascend910b`）/ 910_93（`ascend910_93`）等支持 `DataCopyPad` 的 AI 处理器 |
| 软件栈 | CANN Toolkit 8.x（含 Ascend C 头文件、`bisheng` 编译器、`compiler/tikcpp/ascendc_kernel_cmake`） |
| 驱动/固件 | 与所用 CANN 版本配套 |
| 辅助工具 | Python 3 + numpy（仅 `scripts/` 下数据生成与结果校验使用）；`g++`（编译 aclnn 调用样例） |

编译前需使 CANN 环境变量生效：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
# 或者显式指定安装路径
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
```

## 三、工程结构

工程根目录仅包含以下 6 项，无 Git 元数据、无编译产物与缓存：

```
add_custom/
├── op_host/                        # Host 侧实现
│   ├── add_custom.cpp              # 算子原型注册、Shape/DataType 推导、Tiling 计算
│   └── add_custom_tiling.h         # Tiling 数据结构（Host / Kernel 共用）
├── op_kernel/                      # Kernel 侧实现
│   └── add_custom.cpp              # 核函数 add_custom：CopyIn / Compute / CopyOut 三级流水
├── scripts/                        # 辅助脚本与测试脚本
│   ├── gen_data.py                 # 生成 x.bin / y.bin / z_golden.bin / shape.txt
│   ├── verify_result.py            # 与标杆结果逐元素比对，输出 PASS / FAIL
│   ├── test_aclnn_add_custom.cpp   # aclnn 单算子调用样例（读取 bin、调用、回写 z.bin）
│   └── run_test.sh                 # 端到端验证入口：生成数据 -> 调用 -> 校验
├── build.sh                        # 构建入口（bash build.sh）
├── CMakeLists.txt                  # 构建配置（Host 静态库 + Ascend C Kernel 静态库）
└── README.md                       # 本文件
```

## 四、实现说明

### 4.1 Host 侧（`op_host/`）

1. **算子原型注册**：`AddCustom` 继承 `OpDef`，声明 `Input("x")`、`Input("y")`、`Output("z")`，均为 `REQUIRED`、`DT_FLOAT16`、`FORMAT_ND`；`AICore()` 绑定 tiling 函数并声明 `ascend910b`、`ascend910_93` 两个配置。
2. **Shape / DataType 推导**：`IMPL_OP_INFERSHAPE(AddCustom)` 注册 `InferShape`（输出形状 = 输入形状）与 `InferDataType`（输出 dtype = 输入 dtype）。
3. **Tiling 计算**：`AddCustomTilingFunc` 完成输入校验（2 维、float16、x/y 同形状）、平台信息查询（AIV 核数、UB 容量）与切分参数计算，最后写入 tiling 数据并设置 `blockDim` 与 `TilingKey = 1`。

Tiling 关键逻辑：

- 单个 tile 的元素数：`tileLength = alignDown((UB - 8KB) / (3 * 2) / 2B, 16)`，即 UB 需同时容纳 `x`、`y`、`z` 三块数据并开启双缓冲；
- 多核切分：`perCoreLength = alignUp(ceil(totalLength / usedCoreNum), 16)`，保证每个核的起始偏移天然 32B 对齐；数据量较小时按需减少使用核数；
- `alignNum = 32B / 2B = 16`，作为两侧共同的对齐基准下发。

Tiling 字段（`op_host/add_custom_tiling.h`，Host / Kernel 严格一致）：

| 字段 | 含义 |
| --- | --- |
| `totalLength` | 元素总数 `N2 * N1` |
| `perCoreLength` | 每核负责的元素数（已 32B 对齐） |
| `tileLength` | 单次搬运 / 计算的元素数（已 32B 对齐） |
| `tileNum` | 每核循环次数参考值 `ceil(perCoreLength / tileLength)` |
| `alignNum` | 32B 对齐对应的元素数（float16 为 16） |

### 4.2 Kernel 侧（`op_kernel/`）

- `TPipe` + `TQue`（`VECIN` × 2、`VECOUT` × 1，`BUFFER_NUM = 2`）实现双缓冲三级流水：`CopyIn`（GM→UB）、`Compute`（`Add`）、`CopyOut`（UB→GM）。
- 每核按 `blockIdx * perCoreLength` 定位数据起点，`coreLength = min(perCoreLength, totalLength - startOffset)`，数据量小于核数时空闲核直接返回。
- `Process()` 分三段：
  1. 整 tile 循环：长度为 `tileLength` 的整块，`DataCopy` 搬移（元素数已 32B 对齐）；
  2. 主体剩余：长度为 `alignNum` 整数倍但不足一个 tile，仍用 `DataCopy`；
  3. 尾块：不足 32B 的部分（1~15 个元素），使用 `DataCopyPad` + `DataCopyExtParams`（`blockLen` 以字节为单位）搬入搬出，避免越界读。
- 核函数入口：`extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)`，通过 `GET_TILING_DATA` 取参，`TILING_KEY_IS(1)` 分支执行 `Process()`；本算子不使用 workspace。

## 五、编译命令

在工程根目录执行：

```bash
chmod +x build.sh scripts/run_test.sh

# 默认 SoC = ascend910b，并行度 = nproc
bash build.sh

# 指定 SoC 与并行度
bash build.sh --soc=ascend910b -j16

# 清理编译产物
bash build.sh --clean
```

等价的手动方式：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=$PWD/build_out \
      -DASCEND_CANN_PACKAGE_PATH=${ASCEND_HOME_PATH} \
      -DASCEND_COMPUTE_UNIT=ascend910b
cmake --build build --parallel 16
cmake --install build
```

产物（`build_out/`）：

| 产物 | 说明 |
| --- | --- |
| `build_out/lib/libadd_custom_op_host.a` | Host 侧算子原型 / Shape 推导 / Tiling 代码静态库 |
| `build_out/lib/libadd_custom_kernel.a` | Kernel 侧 Ascend C 算子静态库（由 `ascendc_library` 按目标 SoC 架构编译） |

说明：供 aclnn 调用的自定义算子包 `custom_opp_<os>_<arch>.run` 与 `op_api/`（`aclnn_add_custom.h`、`libcust_opapi.so`）由 CANN 算子打包工具基于上述产物生成；本工程负责源码、编译配置与编译入口。

## 六、验证方法

### 6.1 数据与标杆生成

```bash
# 默认 shape [512, 256]
python3 scripts/gen_data.py

# 自定义 shape；建议同时覆盖非 32B 对齐场景（如 3 x 5）
python3 scripts/gen_data.py --n2 3 --n1 5 --out-dir scripts/data_small
```

产物：`x.bin`、`y.bin`（float16，ND）、`z_golden.bin`（标杆结果）、`shape.txt`、`meta.json`。

### 6.2 端到端验证（aclnn 单算子调用）

```bash
# 前置：已生成 op_api 并安装 custom_opp_*.run；未安装时可用 --install 指定算子包
bash scripts/run_test.sh --n2 512 --n1 256
bash scripts/run_test.sh --n2 3 --n1 5            # 覆盖尾块路径
bash scripts/run_test.sh --install ./custom_opp_*.run
```

脚本依次执行：生成数据 → 编译并运行 `scripts/test_aclnn_add_custom.cpp`（读取 bin、调用 `aclnnAddCustomGetWorkspaceSize` / `aclnnAddCustom`、回写 `z.bin`）→ 调用 `verify_result.py` 比对。期望输出：

```
[INFO] shape         : 512x256
[INFO] element count : 131072
[INFO] max abs diff  : 0.000000e+00
[PASS] add_custom 结果校验通过（rtol=0.001, atol=0.001）
```

### 6.3 单独校验已有输出

```bash
python3 scripts/verify_result.py --data-dir scripts/data --rtol 1e-3 --atol 1e-3
```

`verify_result.py` 会检查元素数、`shape.txt` 一致性，并逐元素比较 `z.bin` 与 `x + y`（float16 正确舍入结果），误差超阈值时打印前若干个不一致下标并以非 0 退出。

## 七、注意事项

- 本工程只包含源码与脚本，不包含 `.git/`、`.gitignore`、编译产物、日志或压缩包；编译后如不想保留产物，执行 `bash build.sh --clean`。
- `op_host/add_custom_tiling.h` 是 Host 与 Kernel 共用的唯一定义来源，修改字段后无需同步第二份副本。
- 若 CANN 安装路径不在默认位置，用 `--soc` 与 `ASCEND_HOME_PATH`（或 `-DASCEND_CANN_PACKAGE_PATH`）指定。
- 动态 shape（维度为 `-1`）不在本工程支持范围内：tiling 阶段会直接返回失败并打印错误信息。
- 更换 SoC 时除 `--soc` 外无需改代码；如目标平台不支持 `DataCopyPad`，需改用掩码方式处理尾块。
