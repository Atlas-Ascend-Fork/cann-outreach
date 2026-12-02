# add_custom 算子（AscendC）

对两个输入张量 `x`、`y` 执行逐元素加法，返回 `z = x + y`。

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom` |
| 输入 | `x`、`y`：float16，shape `[N2, N1]`，数据格式 ND |
| 输出 | `z`：float16，shape `[N2, N1]` |
| 计算逻辑 | `z[i] = x[i] + y[i]` |
| 分核策略 | 按 `blockDim` 均分总长度，尾部余数由每个核的部分块处理 |
| 搬运对齐 | DataCopy 按 32B 对齐，half 下即 16 个元素（`ALIGN_NUM`） |
| 流水 | 双缓冲（`BUFFER_NUM = 2`），单块上限 8192 个 half（`TILE_MAX_ELEM`） |

## 目录结构

```
add_custom/
├── op_host/
│   └── add_custom_tiling.h      # Tiling 结构与常量 + Host 侧 Tiling 计算（三处共用）
├── op_kernel/
│   └── add_custom.cpp           # Kernel 实现 + Host 调用入口（单 TU）
├── scripts/
│   ├── gen_data.py              # 生成 x / y / z_ref 测试数据
│   └── verify_result.py         # 比对实际输出与参考输出
├── main.cpp                     # 主程序（CPU 调试 / NPU 两种模式）
├── build.sh                     # 一键构建（加载 CANN 环境 + cmake + make）
├── CMakeLists.txt               # 构建脚本，产出 CPU 调试版与 NPU 运行版
└── README.md
```

## 实现要点

- **Kernel 侧**：`KernelAdd` 类负责 `Init / Process`，内部按 `CopyIn → Compute → CopyOut`
  三段流水推进；尾块（`remain`）单独走一次搬运，保证不能整除 `tileLength` 的元素也被计算。
- **Tiling**：`AddCustomComputeTiling`（`op_host/add_custom_tiling.h`）先按核数均分总长度，
  再把块长与余数按 `ALIGN_NUM`（16 元素）对齐；每个核处理长度 =
  `tileNum * tileLength + remain`。该函数同时被 Kernel 侧 Host 入口与 `main.cpp` 调用，
  避免两处各写一份导致口径漂移。
- **单编译单元**：Kernel 与 Host 入口放在同一个 `op_kernel/add_custom.cpp` 中，
  通过 `ASCENDC_CPU_DEBUG` 宏区分两种构建：
  - 定义该宏 → `add_custom_cpu_debug`，在 x86 上直接跑通逻辑（单核）；
  - 未定义该宏 → `add_custom_do`，申请 tiling 显存后以 `blockDim` 个核启动 `add_custom`。
- **主程序**：`main.cpp` 同一份代码支持两种模式，`ASCENDC_CPU_DEBUG` 下用
  `ICPU_RUN_KF` 直接跑 kernel，否则走 `aclInit → H2D → add_custom_do → D2H` 通路。

## 构建

```bash
# 需已安装 CANN，且 /usr/local/Ascend/ascend-toolkit/set_env.sh 存在
bash build.sh
```

产物在 `build/` 下：

- `add_custom_cpu`：CPU 调试版（`-DASCENDC_CPU_DEBUG`）
- `add_custom_npu`：NPU 运行版（bisheng 编译）

## 运行与校验

```bash
mkdir -p input output
python3 scripts/gen_data.py --n2 32 --n1 1024 --out ./input
./build/add_custom_cpu 32 1024 8        # 参数：N2 N1 blockDim，可省略用默认值
python3 scripts/verify_result.py --z ./output/z.bin --ref ./input/z_ref.bin --tol 1e-3
```

`gen_data.py` 在 `[-8, 8)` 均匀取数生成 `x`、`y`（fp16），并写出 `z_ref = x + y`；
`verify_result.py` 按绝对误差统计超差元素数，全部满足容差输出 `PASS`。

## 说明

- 目录内容整理自本地开发的 add_custom 工程：除把 `AddCustomTilingData`、三个常量与
  Tiling 计算函数抽到 `op_host/add_custom_tiling.h` 外，Kernel 与 Host 计算逻辑与源文件一致。
- **修正了一处会导致计算结果为空的分核缺陷**：原实现直接按 `blockDim = min(核数, 总长度)`
  分核，当单核长度小于 `ALIGN_NUM`（16 元素）时，`tileLength` 向下取整为 0，该核一个元素都不搬运
  （例如总长 16、8 核，或总长 1024、100 核）。现改为先按 `总长度 / ALIGN_NUM` 限制最大核数，
  保证每核至少一个对齐块；`main.cpp` 同时对 `元素个数 < 16` 的输入直接报错。
- 未在昇腾环境实机构建；`build.sh`、Python 脚本与 `main.cpp`（CPU/NPU 两种模式）已在本地做过
  语法检查，Tiling 计算用 87 组 (总长度, 核数) 组合做了不变量测试，上机后请先跑一次 CPU 调试版确认。
- `ComputeTiling` 对 `remain` 按 16 元素向下对齐，若单个核负责长度 `blockLength`
  的尾部不足 16 元素，需要调用方保证输入按 `ALIGN_NUM` 补齐（ND 常规形状天然满足），
  这部分未消耗的元素少于 16 个/核。
