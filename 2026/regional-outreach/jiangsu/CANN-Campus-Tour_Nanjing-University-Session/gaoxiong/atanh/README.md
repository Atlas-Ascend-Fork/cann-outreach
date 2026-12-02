# atanh 算子（AscendC 实现）

基于 AscendC 框架实现的反双曲正切算子 `Atanh`：对输入张量逐元素计算 `y = atanh(x)`。

## 1. 算子功能

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `Atanh`（kernel 入口函数 `atanh`） |
| 计算表达式 | `y = atanh(x) = 0.5 * ln((1 + x) / (1 - x))`，定义域 `x ∈ (-1, 1)` |
| 输入 | `x`：1 个，4 维张量 `[N4, N3, N2, N1]`（语义上对应 `[N, C, H, W]`），数据类型 `float16`，数据格式 `ND` |
| 输出 | `y`：1 个，shape 与 dtype 同输入，数据格式 `ND` |
| 支持的 shape 约束 | 4 维；元素总数 = `N4 * N3 * N2 * N1`，单核按元素切块处理，任意连续长度都可用（含非对齐尾块） |
| 边界行为 | `x = ±1` 时结果为 `±inf`；`|x| > 1` 时结果为 `NaN`（由底层 `Atanh` 指令行为决定，与 IEEE 754 一致） |

## 2. 精度设计

fp16 直接计算 `atanh` 在小值区间会退化：`x` 很小时 `atanh(x) ≈ x`，而 `1 ± x` 在 fp16 下已无法分辨。
因此 Kernel 侧统一按下面的链路计算：

1. `DataCopy` 把 fp16 尾块搬入 UB；
2. `Cast` 把 fp16 升到 fp32；
3. 在 fp32 上调用 `Atanh` 计算；
4. `Cast` 回 fp16 后搬出。

所以工程内 4 维 shape、`float16`、`ND` 的输入输出保持不变，中间计算精度为 fp32。

> 若所使用的 CANN 版本没有提供 `Atanh` 高阶接口，可把 `op_kernel/atanh.cpp` 中的 `Atanh(dstFp32, srcFp32, curLength)`
> 替换为等价的 `0.5 * Ln((1 + x) / (1 - x))` 组合（`Adds`/`Muls`/`Div`/`Ln`），其余流水结构不变。

## 3. 适用环境

| 项目 | 要求 |
| --- | --- |
| 硬件 | Ascend 910B 系列（`ascend910b`，Atlas A2 训练/推理产品） |
| 软件 | CANN 8.0 及以上（含 `compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake`） |
| 操作系统 | Linux（aarch64 / x86_64），或 Windows 下的 WSL/Git Bash 环境 |
| 构建工具 | CMake ≥ 3.16、make/ninja、g++（随 CANN 工具链提供） |
| 脚本依赖 | `bash/sh`；`scripts/test_atanh.py` 额外需要 Python 3.8+ 与 numpy |
| 运行时 | 设置 `ASCEND_HOME_PATH` 指向 CANN 安装目录 |

## 4. 工程结构

```text
atanh/
├── op_host/                    # Host 侧实现与 tiling
│   ├── atanh.cpp               # OpDef 注册、TilingFunc、InferShape/InferDataType
│   └── atanh_tiling.h          # TilingData 定义（AtanhTilingData）
├── op_kernel/                  # Kernel 侧实现
│   └── atanh.cpp               # KernelAtanh：切块、双缓冲流水、fp32 计算
├── scripts/                    # 辅助脚本与测试/验证脚本
│   ├── verify_project.sh       # 工程结构与关键代码静态自检
│   ├── run_test.sh             # 验证入口：结构自检 → 构建 → 精度工具
│   └── test_atanh.py           # 数据生成与精度比较（numpy 黄金值）
├── build.sh                    # 构建入口
├── CMakeLists.txt              # 构建配置
└── README.md                   # 本文件
```

## 5. Tiling 设计

Host 侧 `TilingFunc` 依据平台的 AIV 核数与 UB 大小计算切分参数，写入 `AtanhTilingData`：

| 字段 | 含义 |
| --- | --- |
| `totalLength` | 输入张量元素总数（4 维 shape 的乘积） |
| `tileLength` | 单次处理元素数，按 128 元素对齐，由 UB 容量推导 |
| `tileNum` | 总块数 = `ceil(totalLength / tileLength)` |
| `tilesPerCore` | 每个 AIV 核处理的块数 = `ceil(tileNum / blockDim)` |

单个元素在 UB 上的开销按 `输入 fp16 + 输出 fp16 + 两份 fp32 中间量 = 12 字节`、双缓冲（×2）估算，
即 `tileLength = floor(UB 大小 / 24)` 再向下按 128 对齐，因此 910B（UB 192 KB）上单块为 8192 元素。

Kernel 侧映射关系（与 Host 侧字段一一对应）：

```text
startTile = blockIdx * tilesPerCore
for i in [0, tilesPerCore):
    tileIdx = startTile + i
    if tileIdx >= tileNum: break
    offset   = tileIdx * tileLength
    curLen   = min(tileLength, totalLength - offset)
    CopyIn → Compute → CopyOut
```

处理空张量（`totalLength == 0`）时 `tileNum = 0`，Kernel 循环立即退出，不会越界访问。

## 6. 编译

在工程根目录 `atanh/` 下执行：

```bash
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
bash build.sh
```

可选参数与环境变量：

```bash
bash build.sh --clean                    # 清理 build/ 与 output/
ASCEND_SOC_VERSION=ascend910b bash build.sh   # 指定 SOC 版本（默认 ascend910b）
```

构建产物位于 `output/`，中间文件位于 `build/`。这两个目录都是构建时生成的，
提交/交付时不应包含它们（`scripts/verify_project.sh` 会把它们判为不合规）。

## 7. 验证

### 7.1 工程结构自检（无需 CANN 与设备）

```bash
bash scripts/verify_project.sh
```

检查项：根目录恰好包含 `op_host/`、`op_kernel/`、`scripts/`、`build.sh`、`CMakeLists.txt`、`README.md` 六项；
不存在 `.git*` 等 Git 元数据、缓存、编译产物、日志与压缩包；关键源文件非空且包含 `OP_ADD(Atanh)`、
`BEGIN_TILING_DATA_DEF`、`void atanh(`、`GET_TILING_DATA_WITH_STRUCT` 等关键符号。

### 7.2 一键验证入口

```bash
bash scripts/run_test.sh               # 结构自检 + 构建 + 离线精度工具
bash scripts/run_test.sh --skip-build  # 跳过构建，只做结构自检与离线精度工具
```

### 7.3 数据生成与精度比较（numpy 黄金值，numpy 与设备解耦）

```bash
# 生成输入与黄金值（默认 shape 2 3 16 32，float16）
python3 scripts/test_atanh.py --gen-data build/data

# 指定 shape
python3 scripts/test_atanh.py --shape 1 2 8 16 --gen-data build/data

# 比较设备侧输出与黄金值，容差 rtol=1e-3、atol=1e-3
python3 scripts/test_atanh.py --compare build/data/golden_y.bin build/data/output_y.bin

# 无设备环境下自检脚本链路
python3 scripts/test_atanh.py --self-check
```

`golden_y.bin` 由 `numpy.arctanh` 以 float64 计算后按 fp16 落盘，作为对比基准。

### 7.4 设备侧验证

在装有 CANN 与昇腾设备的 Linux 环境上，按 CANN 自定义算子测试方式运行：

1. 用工程 `output/` 下的算子包完成部署（`bash build.sh` 通过后即可，具体落库方式随 CANN 版本略有差异）；
2. 用 `scripts/test_atanh.py --gen-data` 生成的 `input_x.bin` 作为算子输入，输出写入 `output_y.bin`；
3. 执行 `python3 scripts/test_atanh.py --compare build/data/golden_y.bin output_y.bin`，退出码为 0 即表示精度达标。

## 8. 已知限制与扩展

- 仅注册了 `float16` 输入输出与 `ascend910b` 配置；如需 `float32` 或其它 SOC，请在 `op_host/atanh.cpp` 的
  `DataType/Format` 与 `AddConfig` 中扩展，并在 Kernel 侧补充对应类型的处理分支。
- 4 维 shape 目前按整体连续元素处理（ND 格式，不依赖具体轴语义），因此 `[N4, N3, N2, N1]` 的任意取值均可支持。
- tiling 采用「均分块数 + 尾块收缩」策略，非对齐尾块由 `DataCopy` 按实际元素数处理。
