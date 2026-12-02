# add_custom —— 基于 Ascend C 的逐元素加法算子

## 1. 算子功能

`add_custom` 对两个输入张量逐元素相加，输出结果张量。

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom` |
| 数学表达式 | `z = x + y` |
| 输入 `x` | 张量，2 维 `[N2, N1]`，dtype `float16`，format `ND` |
| 输入 `y` | 张量，2 维 `[N2, N1]`，dtype `float16`，format `ND`（与 `x` 同 Shape） |
| 输出 `z` | 张量，2 维 `[N2, N1]`，dtype `float16`，format `ND` |
| 计算类型 | Vector（AIV）逐元素运算 |
| 边界约束 | 支持任意 `N2 * N1`；非 16 元素对齐的尾部由 `DataCopyPad` 自动处理 |

说明：`ND` 格式下 2 维张量在内存中按行优先连续排布，因此 Kernel 侧统一按长度为
`N2 * N1` 的一维连续向量处理，不做下标重排。

## 2. 适用环境

| 项目 | 要求 |
| --- | --- |
| 硬件 | Ascend 910B / 910 系列、Ascend 310P 系列 AI 处理器（需支持 Ascend C Vector 指令） |
| 软件 | Ascend-cann-toolkit 7.0 及以上（含 `compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake`） |
| 编译工具 | `cmake >= 3.16`、`g++ >= 7.3`（或 CANN 自带 `bisheng` 工具链） |
| 运行依赖 | `AscendCL`（`libascendcl.so`）、`libtiling_api.so`、`libregister.so`、`libplatform.so` |
| 脚本依赖 | `python3 >= 3.6`；`scripts/gen_data.py` 需 `numpy` |

环境变量（每次新开 shell 都需要执行）：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
```

## 3. 工程结构

```text
add_custom/
├── op_host/                        # Host 侧实现与 tiling
│   ├── add_custom_tiling.h         # Tiling 结构体定义（Host / Kernel 共用）
│   ├── add_custom_tiling.cpp       # Tiling 计算实现（切核、切 tile、对齐）
│   └── main.cpp                    # Host 驱动：内存管理、核函数下发、覆盖性与精度校验、性能统计
├── op_kernel/                      # Kernel 侧实现
│   └── add_custom.cpp              # 核函数 add_custom + KernelAdd 计算类
├── scripts/                        # 辅助 / 测试 / 验证脚本
│   ├── gen_data.py                 # 生成 float16 输入与 CPU 金标准
│   ├── verify_result.py            # 输出与金标准逐元素比对（atol / rtol）
│   ├── simulate_kernel.py          # 无硬件仿真：Tiling / Kernel 逻辑校验与优化对比
│   └── check_delivery.py           # 交付结构自检（目录、禁用文件、README 完整性）
├── build.sh                        # 构建入口
├── CMakeLists.txt                  # 构建配置
└── README.md                       # 本文件
```

## 4. 编译命令

```bash
cd add_custom

# NPU 真机模式（默认），目标芯片 Ascend910B1
./build.sh

# 指定芯片
./build.sh npu Ascend310P3

# CPU 仿真模式（无需 NPU 设备，可直接验证精度）
./build.sh cpu

# 仅做交付结构自检
./build.sh check

# 清理
./build.sh clean
```

构建产物：`build/add_custom_main`。

等价的手工命令：

```bash
mkdir -p build && cd build
cmake .. -DRUN_MODE=npu -DSOC_VERSION=Ascend910B1 \
         -DASCEND_CANN_PACKAGE_PATH=${ASCEND_HOME_PATH}
cmake --build . -j
```

## 5. 验证方法

### 5.1 驱动内置校验（推荐）

`add_custom_main` 会自行生成输入、执行算子，并做两层相互独立的校验：

1. **覆盖性**：输出缓冲区执行前预填 NaN 哨兵（`0xFFFF`），执行后统计残留 NaN，检测 tiling 切分错误
   导致的"漏写 / 重叠"；
2. **精度**：有效区间 `[0, N2 * N1)` 与 Host 侧 float32 金标准逐元素比对（`atol = rtol = 1e-3`）。

```bash
./build/add_custom_main --n2=32 --n1=1024

# 重复下发 100 次统计 Device 侧核函数耗时与有效带宽（读 x + 读 y + 写 z）
./build/add_custom_main --n2=1024 --n1=1024 --iters=100
```

期望输出：

```text
[INFO] shape=[32, 1024], totalLength=32768 (aligned 32768), blockDim=8, tileLength=4096
[PERF] mode=npu, iters=1, avg kernel time = 0.0xxx ms, effective bandwidth = x.xxx GB/s
[INFO] coverage check passed: 32768 / 32768 elements written
[INFO] max abs error = 0.000000, mismatched elements = 0 / 32768
[SUCCESS] add_custom result verification passed
```

> CPU 仿真模式下 `mode=cpu-sim`，耗时为 Host 侧墙钟时间，仅作相对参考，不代表真机性能。

### 5.2 落盘 + 独立脚本校验

```bash
# 生成测试数据（numpy 随机 float16）
python3 scripts/gen_data.py --n2 32 --n1 1024 --seed 0 --out ./output

# 运行并落盘 input_x.bin / input_y.bin / output_z.bin / golden_z.bin
./build/add_custom_main --n2=32 --n1=1024 --dump-dir=./output

# 逐元素比对
python3 scripts/verify_result.py --out ./output --length 32768 --atol 1e-3 --rtol 1e-3
```

`verify_result.py` 判定条件：`|actual - golden| <= atol + rtol * |golden|`，
退出码 `0` 表示通过，`1` 表示超差，`2` 表示文件缺失或参数错误。

### 5.3 交付结构自检

```bash
python3 scripts/check_delivery.py --root . --strict
```

校验根目录是否"有且仅有"六项、是否存在 `.git/` 等元数据与编译产物、README 是否覆盖
功能 / 环境 / 编译 / 验证四项说明。

> 注意：自检应在**未生成测试产物**的状态下执行。`build/`、`output/`、`*.bin` 等运行期产物
> 均会被判定为"禁止出现的文件"，提交前请先 `./build.sh clean` 并清理测试数据目录。

### 5.4 无硬件功能仿真校验

没有 CANN / NPU 的机器上，可用 `simulate_kernel.py` 对算子做逻辑级校验：脚本把 Host 侧 Tiling 与
Kernel 侧逐核逐 tile 流程逐条复刻为 Python（常量直接解析自 `add_custom_tiling.h`），对边界 Shape、
极端核数提示、随机 Shape 验证以下断言：

| 编号 | 断言 |
| --- | --- |
| C1 | 对齐区间内每个元素被写且仅被写一次（无漏写 / 无重叠） |
| C2 | 任何 tile 的读写范围不越过 `[0, totalLength)` |
| C3 | 3 队列 × 双缓冲的 UB 占用不超过 192 KB |
| C4 | 走对齐 `DataCopy` 的 tile 满足"长度 32B 整数倍且 GM 起点 32B 对齐" |
| C5 | 各核处理长度均衡度统计（`max / min`） |
| C6 | float16 向量加法舍入误差落在 `atol = rtol = 1e-3` 验收阈值内 |

```bash
python3 scripts/simulate_kernel.py --random 300 --compare   # 全量扫描 + 优化前后对比
python3 scripts/simulate_kernel.py --shape 33,1001          # 单 Shape，打印逐核明细
```

退出码 `0` 表示全部断言通过。该脚本校验的是 **Tiling / 流程逻辑**，不能替代真机上的精度与性能验证。

## 6. 实现说明

### 6.1 数据流

```text
            MTE2                Vector              MTE3
GM(x) ───────────────► UB(xLocal) ┐
                                   ├─► Add ─► UB(zLocal) ─────► GM(z)
GM(y) ───────────────► UB(yLocal) ┘
```

### 6.2 Tiling 策略

1. 元素总数 `totalLength = N2 * N1`，向上对齐到 16 元素（half 下 32 Byte，即 1 个 DataBlock）。
2. 切核：`coreNum = min(ceil(totalLength / MIN_ELEM_PER_CORE), 可用核数)`，
   避免小 Shape 启动大量空转核。
3. `blockLength = alignUp(ceil(totalLength / coreNum), 16)`，每核处理连续区间
   `[blockIdx * blockLength, ...)`，最后一核按 `totalLength` 截断。`blockLength` 对齐到 16 元素后，
   每个核的区间起点都是 32B 对齐的，整 tile 可以直接走对齐 `DataCopy` 快路径。
4. `tileLength = min(MAX_TILE_ELEM_NUM, blockLength)`。`MAX_TILE_ELEM_NUM` 由 UB 预算推导：
   `128 KB / (3 队列 × 2 缓冲 × 2 B) = 10922`，再向下对齐到 16 元素得 **10912 元素**（单缓冲约 21.3 KB）。
   UB 总预算只占 910B / 310P 单核 192 KB 的 2/3，其余留给事件标志与编译器临时空间。
5. Tiling 结构体按值随核函数入参下发，Host 与 Kernel 共用 `op_host/add_custom_tiling.h`，
   保证二进制布局一致。

### 6.3 性能与校验要点

| 类别 | 措施 | 说明 |
| --- | --- | --- |
| 流水 | 双缓冲 `BUFFER_NUM = 2` | `CopyIn / Compute / CopyOut` 三级流水，隐藏 MTE 搬运时延 |
| 计算 | `AscendC::Add` 全向量化 | 无标量逐元素循环 |
| 搬运 | 对齐 `DataCopy` 快路径 | 长度 32B 整数倍且 GM 起点 32B 对齐时单条指令整块搬运；不满足则回退 `DataCopyPad`。本工程 Host 侧已对齐 `totalLength` 与 `blockLength`，运行时全部 tile 命中快路径 |
| Tiling | 大 tile（10912 元素） | 单核内循环与 `EnQue / DeQue` 同步次数较 8192 元素时减少约 25% |
| Host | 页锁定内存 `aclrtMallocHost` | H2D / D2H 免去可分页内存的内部中转 |
| Host | Event 计时 `--iters` | `aclrtRecordEvent / aclrtElapsedTime` 统计 Device 侧纯核函数时间与有效带宽 |
| 校验 | NaN 哨兵覆盖性检查 | 输出预填 `0xFFFF`，残留 NaN 即为漏写，与精度校验相互独立 |
| 校验 | `simulate_kernel.py` | 无硬件环境下对 Tiling / 流程逻辑做覆盖性、越界、UB 预算、快路径判定校验 |

- **越界核空转**：`startOffset >= totalLength` 的核直接返回，避免无效搬运。

### 6.4 关键接口

| 接口 | 作用 |
| --- | --- |
| `KernelAdd::Init` | 构建 GM 视图、计算本核区间、申请 UB 队列 |
| `KernelAdd::Process` | 按 tile 循环，驱动三级流水 |
| `KernelAdd::IsAlignedTile` | 判定 tile 是否满足对齐 `DataCopy` 条件（长度与 GM 起点均 32B 对齐） |
| `CopyIn / Compute / CopyOut` | MTE2 搬入、Vector 计算、MTE3 搬出（各含快 / 慢两条搬运路径） |
| `add_custom(...)` | `extern "C" __global__ __aicore__` 核函数入口 |

## 7. 已知限制

1. 仅支持 2 维 `[N2, N1]`、`float16`、`ND` 格式；其他维度 / dtype 需扩展 `main.cpp` 的 Shape 解析与 Kernel 的数据类型。
2. `main.cpp` 的 `blockDim` 默认按 `--block-dim` 提示值（默认 8）与实际元素数共同决定；
   如需按真实芯片核数下发，可在 Host 侧接入 `platform_ascendc::PlatformAscendC::GetCoreNumAiv()`。
3. CPU 仿真模式（`./build.sh cpu`）用于精度自测，不反映真机性能。
4. 优化项（快路径命中、循环次数下降、带宽提升）均未经真机实测；`--iters` 性能统计需在有 NPU 的环境运行后才能得到真实数据。
5. `simulate_kernel.py` 只校验 Tiling / 流程逻辑，不校验 Ascend C 指令本身的编译与执行正确性。

## 8. 交付文件清单

| 序号 | 文件 | 说明 |
| --- | --- | --- |
| 1 | `op_host/add_custom_tiling.h` | Tiling 结构体、UB 预算常量与接口声明 |
| 2 | `op_host/add_custom_tiling.cpp` | Tiling 计算实现（切核、对齐、切 tile） |
| 3 | `op_host/main.cpp` | Host 驱动（内存、下发、覆盖性 / 精度校验、性能统计） |
| 4 | `op_kernel/add_custom.cpp` | Kernel 实现（核函数 + 计算类，对齐快 / 慢双路径） |
| 5 | `scripts/gen_data.py` | 测试数据生成 |
| 6 | `scripts/verify_result.py` | 结果校验 |
| 7 | `scripts/simulate_kernel.py` | 无硬件功能仿真校验与优化前后对比 |
| 8 | `scripts/check_delivery.py` | 交付结构自检 |
| 9 | `build.sh` | 构建入口 |
| 10 | `CMakeLists.txt` | 构建配置 |
| 11 | `README.md` | 说明文档 |
