# Relu 算子（Ascend C）

基于 Ascend C 框架实现的 ReLU 激活算子，采用 **Kernel 直调（Kernel Launch）** 方式开发，
包含完整的 Host 侧下发逻辑、Kernel 侧向量化实现、Tiling 切分、构建脚本与测试脚本。

## 1. 算子功能

ReLU（Rectified Linear Unit）为逐元素激活函数：

```
y[i] = max(x[i], 0)
```

即输入元素大于 0 时原样输出，小于等于 0 时输出 0。在 float16 下该运算为精确计算，
不存在精度损失。

### 规格说明

| 项目 | 规格 |
| --- | --- |
| 算子名称 | `Relu`（工程名 `relu_custom`，Kernel 入口 `relu_custom`） |
| 输入个数 | 1 个，记作 `x` |
| 输出个数 | 1 个，记作 `y` |
| 数据类型 | float16（half） |
| 数据格式 | ND |
| 输入 shape | 4 维 `[N4, N3, N2, N1]`，各维均大于 0 |
| 输出 shape | 与输入一致 |
| 元素总数 | 1 ~ 4294967295（受 tiling 字段与搬运长度约束） |

支持的典型 shape（元素总数 = N4 × N3 × N2 × N1）：

| Shape | 元素个数 | 说明 |
| --- | --- | --- |
| [2, 2, 4, 128] | 2048 | 默认测试 shape |
| [1, 1, 1, 128] | 128 | 小于 32B 对齐粒度的尾块场景 |
| [1, 4, 32, 64] | 8192 | 常见中间层 shape |
| [8, 16, 32, 32] | 131072 | 多核大块场景 |

## 2. 工程结构

```
relu_ascendc/
├── op_host/                    # Host 侧实现与 Tiling
│   ├── data_utils.h            # 二进制文件读写与日志宏
│   ├── relu_tiling.h           # Tiling 数据结构 + Tiling 计算接口（Host/Kernel 共用）
│   ├── relu_tiling.cpp         # Tiling 切分算法实现
│   └── relu_host.cpp           # Host 主流程：参数解析、Tiling、内存申请、Kernel 下发
├── op_kernel/                  # Kernel 侧实现
│   └── relu_kernel.cpp         # Relu Kernel（多核并行 + 双缓冲流水 + DataCopyPad 尾块）
├── scripts/                    # 辅助脚本与测试脚本
│   ├── gen_data.py             # 生成输入数据 x 与 golden 结果 y
│   ├── verify_result.py        # 校验算子输出与 golden 一致性
│   └── run_test.sh             # 一键测试：构建 -> 生成数据 -> 运行 -> 校验
├── build.sh                    # 构建入口（自动检测 CANN 环境并调用 CMake）
├── CMakeLists.txt              # 构建配置（cpu / sim / npu 三种模式）
└── README.md                   # 本文档
```

各文件职责：

| 文件 | 职责 |
| --- | --- |
| `op_host/relu_tiling.h` | 定义 `ReluTilingData` 及 `ComputeReluTiling()` 声明，Host 与 Kernel 共享 |
| `op_host/relu_tiling.cpp` | 实现多核均分、32B 对齐、核内 tile 切分算法 |
| `op_host/relu_host.cpp` | 解析参数、准备数据、申请 device 内存、下发 Kernel、回写结果 |
| `op_kernel/relu_kernel.cpp` | 实现 `relu_custom` Kernel 与真机下发封装 `relu_custom_do` |
| `build.sh` | 构建入口：检查 CANN 路径、加载环境、调用 CMake |
| `CMakeLists.txt` | 构建配置：Kernel 库 + Host 可执行程序 |

## 3. 适用环境

| 项目 | 要求 |
| --- | --- |
| 硬件 | Ascend 910B / 310B 系列（AIV 向量核），需安装对应驱动与固件 |
| CANN | 8.0.RC1 及以上（含 `ascendc_kernel_cmake`、`tikicpulib`） |
| 操作系统 | Linux（Ubuntu 18.04+、openEuler、CentOS 等） |
| 编译工具 | CMake ≥ 3.16、GCC ≥ 7.3、GNU Make 或 Ninja |
| 脚本环境 | Bash、Python ≥ 3.6、NumPy ≥ 1.17 |
| 环境变量 | 需 `source /usr/local/Ascend/ascend-toolkit/set_env.sh`（`build.sh` / `run_test.sh` 也会自动依次尝试 `${CANN}/bin/setenv.bash`、`${CANN}/set_env.sh`） |

> 说明：尾块使用 `DataCopyPad` 完成非 32B 对齐搬运，该接口在 Ascend 910B / 310B 上可用。
> 若需在 Ascend 310P 等不支持 `DataCopyPad` 的产品上运行，可把 `op_kernel/relu_kernel.cpp`
> 中尾块分支改为“按 32B 对齐搬运 + 只计算有效元素”（Host 侧需按 32B 对齐分配 device 内存）。

## 4. 编译

### 4.1 准备环境

```bash
# 以 root 安装路径为例，按实际安装位置调整
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

### 4.2 执行构建

```bash
cd relu_ascendc
bash build.sh
```

`build.sh` 支持以下选项：

| 选项 | 说明 | 默认值 |
| --- | --- | --- |
| `--run-mode <cpu\|sim\|npu>` | 运行模式：CPU 调试 / 仿真 / 真机 | `npu` |
| `--soc-version <SOC>` | SoC 型号，如 `Ascend910B1`、`Ascend910B4` | `Ascend910B1` |
| `--build-type <Release\|Debug>` | 构建类型 | `Release` |
| `--jobs <N>` | 并行编译任务数 | `nproc` |
| `--ascend-home <PATH>` | CANN 安装路径 | 自动探测 |
| `--clean` | 构建前清空 `build/` | 关闭 |

构建示例：

```bash
# 真机模式（默认）
bash build.sh --run-mode npu --soc-version Ascend910B1

# CPU 调试模式（无 NPU 时也可验证算子逻辑）
bash build.sh --run-mode cpu

# 仿真模式
bash build.sh --run-mode sim --soc-version Ascend910B1
```

### 4.3 构建产物

构建产物统一输出到 `build/` 目录，不污染工程根目录：

| 产物 | 说明 |
| --- | --- |
| `build/relu_custom` | Host 直调可执行程序 |
| `build/libascendc_kernels_<run_mode>.so` | Kernel 库（cpu / sim / npu 对应不同后缀，实际文件名以构建输出为准） |

三种运行模式的区别：

- `npu`：Kernel 编译为 Ascend C Kernel 库，Host 通过 ACL 申请 device 内存并以
  `<<<blockDim, nullptr, stream>>>` 方式下发 Kernel，运行在真实 NPU 上。
- `sim`：Kernel 编译方式与真机一致，运行期加载 CANN 仿真器库，用于无 NPU 环境下验证。
- `cpu`：Kernel 编译为 `tikicpulib` CPU 桩库，Host 在 CPU 上以 `ICPU_RUN_KF` 方式直接
  调用 Kernel 函数，适合快速验证 Tiling 与计算逻辑。

## 5. 运行与验证

### 5.1 一键测试（推荐）

```bash
bash scripts/run_test.sh --run-mode npu --shape 2,2,4,128
```

脚本依次完成：构建 -> 生成 `build/input/input_x.bin` 与 `build/output/golden.bin` -> 运行算子生成
`build/output/output_y.bin` -> 与 golden 比对的完整流程，成功时输出：

```
[run_test] 步骤 4/4: 校验结果
[verify] 元素个数 = 2048, 最大绝对误差 = 0
[verify] PASS
[run_test] 测试完成: PASS
```

常用调用方式：

```bash
# CPU 调试模式下测试（无需 NPU）
bash scripts/run_test.sh --run-mode cpu

# 更换 shape 并在已有构建产物上直接测试
bash scripts/run_test.sh --shape 8,16,32,32 --skip-build
```

### 5.2 分步验证

```bash
# 1) 生成测试数据：input_x.bin（输入）与 golden.bin（期望输出）
python3 scripts/gen_data.py --shape 2,2,4,128 --input-dir ./build/input --output-dir ./build/output

# 2) 运行算子（真机 / 仿真 / CPU 调试均可，需先按 4.2 节完成对应模式构建）
./build/relu_custom --shape 2,2,4,128 \
    --input ./build/input/input_x.bin --output ./build/output/output_y.bin

# 3) 校验输出
python3 scripts/verify_result.py ./build/output/output_y.bin ./build/output/golden.bin
```

> 测试数据默认置于 `build/` 下，交付前执行 `rm -rf build` 即可清除全部构建产物与测试数据。

`./build/relu_custom` 参数说明：

| 参数 | 说明 | 默认值 |
| --- | --- | --- |
| `--shape <N4,N3,N2,N1>` | 4 维 shape，支持逗号 / 空格 / `x` 分隔 | `2,2,4,128` |
| `--block-dim <N>` | 参与计算的 AI Core 个数，`0` 表示由 Tiling 自动选择；不能超过设备实际 AIV 核数 | `0` |
| `--device-id <N>` | NPU 设备编号（仅真机模式有效） | `0` |
| `--input <FILE>` | 输入二进制文件 | `./input/input_x.bin` |
| `--output <FILE>` | 输出二进制文件 | `./output/output_y.bin` |
| `-h, --help` | 打印帮助 | - |

数据文件格式：float16 原始二进制，按 `[N4, N3, N2, N1]` 行优先顺序展平，无文件头；
文件字节数应等于 `元素总数 × 2`，Host 程序会校验文件大小与 shape 是否匹配。

### 5.3 测试脚本说明

| 脚本 | 说明 | 关键参数 |
| --- | --- | --- |
| `scripts/gen_data.py` | 生成 `[-10, 10]` 均匀分布的 float16 输入及 golden 结果 | `--shape`、`--seed`、`--low`、`--high`、`--input-dir`、`--output-dir` |
| `scripts/verify_result.py` | 逐元素比对输出与 golden，默认严格比较（`rtol`/`atol` 为 0），失败时打印前若干个错误元素并返回非 0 | 位置参数：`<output.bin> <golden.bin>`；可选 `--rtol`、`--atol`、`--show` |
| `scripts/run_test.sh` | 一键串联构建、数据生成、运行与校验（数据落在 `build/input`、`build/output`） | `--run-mode`、`--shape`、`--soc-version`、`--skip-build` 等 |

## 6. 实现说明

### 6.1 整体流程

```
Host 侧（relu_host.cpp）
  解析 shape/参数
        │
        ▼
  ComputeReluTiling()  ── 计算多核切分与核内 tile
        │
        ▼
  申请 Host/Device 内存，读取 input_x.bin
        │
        ▼
  拷贝 ReluTilingData 到 GM tiling buffer，下发 Kernel
        │
        ▼
Kernel 侧（relu_kernel.cpp）
  GetBlockIdx() 认领连续 numPerCore 个元素
        │
        ▼
  循环 tile：CopyIn(GM→UB) → Compute(Relu) → CopyOut(UB→GM)
        │
        ▼
  回写 output_y.bin，交给 verify_result.py 校验
```

### 6.2 Tiling 切分策略

`ComputeReluTiling()` 按“多核均分 -> 32B 对齐 -> 核内再切 tile”的思路计算：

1. **元素总数**：`totalLength = N4 × N3 × N2 × N1`，并做溢出检查；
2. **每核元素数**：`numPerCore = AlignUp(ceil(totalLength / blockNum), 16)`，
   即向上取整后对齐到 32B（float16 下 16 个元素 = 32B），保证除最后一个核外，
   每个核的搬运长度都满足对齐要求；
3. **实际核数**：`blockNum = ceil(totalLength / numPerCore)`，去掉尾部空核，
   避免小 shape 时出现空跑核；
4. **核内 tile**：`tileLength = AlignUp(ceil(numPerCore / 8), 16)`，并限制上限为 8192 个
   元素（16KB）。输入 / 输出各双缓冲，共 4 个 buffer，最大占用 64KB UB，满足
   Ascend 910B / 310B 的 UB 容量约束。

以默认 shape `[2, 2, 4, 128]`（2048 个元素）为例，Tiling 结果为：

| 字段 | 值 | 含义 |
| --- | --- | --- |
| `totalLength` | 2048 | 元素总数 |
| `blockNum` | 8 | 使用 8 个 AI Core |
| `numPerCore` | 256 | 每个核负责 256 个元素（512B，32B 对齐） |
| `tileLength` | 32 | 每个 tile 32 个元素（64B），每核 8 个 tile |
| `tailNumLastCore` | 256 | 最后一个核实际负责的元素个数 |

### 6.3 Kernel 侧实现要点

- **多核并行**：每个核通过 `AscendC::GetBlockIdx()` 计算自己负责的 GM 区间
  `[blockIdx × numPerCore, +coreLength)`，各核之间无数据依赖；
- **双缓冲流水**：使用 `TQue<QuePosition::VECIN, 2>` 与 `TQue<QuePosition::VECOUT, 2>`，
  每轮循环按 `CopyIn → Compute → CopyOut` 执行，搬运与计算可流水并行；
- **对齐搬运**：整块使用 `DataCopy`；最后一个核的尾块长度可能不是 32B 对齐，
  使用 `DataCopyPad` 完成非对齐搬运，避免读写越界；
- **向量计算**：调用 Ascend C 向量指令 `AscendC::Relu(yLocal, xLocal, count)`
  一次完成 `max(x, 0)` 计算。
- **Tiling 共享**：Kernel 侧通过 `#include "../op_host/relu_tiling.h"` 复用 Host 侧的
  `ReluTilingData` 定义，保证两侧字段布局一致，避免手工维护两份结构体。

## 7. 常见问题

**Q1：构建时报错“未找到 CANN 安装目录”**

需先执行 `source /usr/local/Ascend/ascend-toolkit/set_env.sh`，或在构建时通过
`bash build.sh --ascend-home <CANN 路径>` 显式指定。

**Q2：运行时提示 device 初始化失败 / 找不到 NPU**

确认驱动与固件已安装，`npu-smi info` 可正常识别设备；容器场景下需正确挂载
`/dev/davinci*`、`/dev/devmm_svm`、`/dev/hisi_hdc` 等设备节点。

**Q3：校验失败且提示“input file size mismatch”**

输入数据文件与 `--shape` 不匹配。请使用同一 shape 重新执行
`python3 scripts/gen_data.py --shape <同一 shape> ...` 生成数据，或检查 `--shape` 参数。

**Q4：CPU 调试模式运行提示找不到动态库**

`run_test.sh` 已自动设置 `LD_LIBRARY_PATH`；若手工运行，请手动补充：

```bash
export LD_LIBRARY_PATH=<CANN>/tools/tikicpulib/lib:<CANN>/tools/tikicpulib/lib/<SOC_VERSION>:$LD_LIBRARY_PATH
```

**Q5：工程内是否包含编译产物？**

不包含。构建产物与测试数据均在运行 `build.sh` / `run_test.sh` 时生成到 `build/` 目录下
（测试数据为 `build/input`、`build/output`），交付前执行 `rm -rf build` 即可恢复为纯净工程。
