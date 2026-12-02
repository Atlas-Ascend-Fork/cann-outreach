# InplaceRsqrt — Ascend C 原位 rsqrt 算子

原位（in-place）计算 `self = 1 / sqrt(self)`，结果直接覆盖输入张量，不额外申请输出张量。
核心计算为一条 `vrsqrt` 向量指令（`AscendC::Rsqrt`），批量处理整块数据，全程无标量循环。

## 1. 算子功能与规格

| 项 | 说明 |
| --- | --- |
| 功能 | `self[i] = 1 / sqrt(self[i])`，原位覆盖输入张量所在的 Global Memory |
| 输入 | `self`：4 维张量 `[N4, N3, N2, N1]` |
| 输出 | 无独立输出；`self` 即输出（in-place） |
| 数据类型 | `float16`（`half`） |
| 数据格式 | `ND`（行优先连续） |
| UB 级计算接口 | `template <typename T> __aicore__ void InplaceRsqrt(const LocalTensor<T>& self, uint32_t count)`，`T = half`，原位覆盖 `self` |
| 核函数入口 | `inplace_rsqrt_kernel(GM_ADDR self, GM_ADDR tiling)` |
| 定义域 | `self[i] > 0`；`0` 会得到 `inf`，负数会得到 `nan`（与 `rsqrt` 的数学定义一致） |

逐元素算子与维度切分方式无关，且 `ND` 格式在内存中连续，因此 Host 侧把
`[N4, N3, N2, N1]` 展平成一维 `N = N4*N3*N2*N1` 后切分，这样搬运单元始终处理
最长的连续数据块，是该类算子的最优处理方式。

## 2. 目录结构

```
inplace_rsqrt/
├── op_host/
│   ├── inplace_rsqrt.asc          Host 侧实现：Tiling 计算 + 核函数直调 + 性能测量 + main 入口
│   └── data_utils.h               二进制数据读写工具
├── op_kernel/
│   ├── inplace_rsqrt_tiling.h     Tiling 常量与结构体（Host / Kernel 共用）
│   └── inplace_rsqrt_kernel.asc   Kernel 实现：InplaceRsqrt 计算原语 + 三级流水 + 核函数入口
├── scripts/
│   ├── golden.py                  标杆计算（float32 下算 1/sqrt 再截断到 float16）
│   ├── gen_data.py                测试数据与标杆生成
│   ├── verify_result.py           精度验证（相对误差判据）
│   ├── run_test.sh                端到端测试（4 组 shape：对齐 / 非对齐尾块 / 奇数长度 / 单元素）
│   └── bench.sh                   性能测量（多 shape 的耗时与有效带宽汇总）
├── build.sh                       构建入口
├── CMakeLists.txt                 构建配置
└── README.md                      本文件
```

## 3. 设计与性能优化要点

1. **向量化，无标量循环**
   计算只有一条向量指令：`AscendC::Rsqrt(dst, src, count)`（即 `vrsqrt`），
   一次下发处理 `TILE_LENGTH = 8192` 个 `half`。没有任何逐元素的标量读写或
   标量循环；分块循环只在块粒度上进行。
   `CMakeLists.txt` 的 `-DUSE_VRSQRT=OFF` 可切到等价的纯向量实现
   `Sqrt + Reciprocal`（2 条向量指令），用于不提供 `vrsqrt` 的架构。

2. **搬运量达到理论下界**
   原位语义使每个元素只需 `GM → UB` 读一次、`UB → GM` 写一次，
   总访存量 `2 × N × 2 B`。没有中间结果落 GM、没有 workspace、
   没有额外的输出张量（相比非原位实现省掉一块 N 字节的显存）。
   相比 `Sqrt → Duplicate(1.0) → Div` 的写法，这里也省掉了一块常量缓冲和两条向量指令。

3. **多核切分 + 512 B 对齐**
   Host 侧先按 `vector core` 数均分，再把每核元素数向上对齐到
   `ALIGN_ELEMENT = 256`（`256 × 2 B = 512 B`），使每个核的 GM 起始地址天然
   512 B 对齐，既满足 `DataCopy` 的 32 B 对齐约束，又对齐 HBM 访问粒度，
   避免跨核错位造成的读写放大。对齐后再反算实际需要的核数，
   避免启动没有数据的空核。

4. **双缓冲三级流水**
   输入队列（`VECIN`）与输出队列（`VECOUT`）深度均为 2（`DOUBLE_BUFFER`），
   于是 `MTE2(GM→UB)`、`Vector(vrsqrt)`、`MTE3(UB→GM)` 三条流水可以重叠：
   搬入第 `i+1` 块的同时计算第 `i` 块、搬出第 `i-1` 块。
   UB 占用 `2 × 2 × 16 KB = 64 KB`（Atlas A2 单核 192 KB），余量充足；
   UB 不是瓶颈，所以没有必要为了省 UB 改用单缓冲原位计算——
   单缓冲不会减少任何 GM 搬运量，却会破坏流水重叠。
   （单缓冲原位版本仍以 `InplaceRsqrt(self, count)` 的形式保留在 kernel 中。）

5. **分块尺寸选择**
   `TILE_LENGTH = 8192`（16 KB）远高于搬运单元的效率拐点（约 512 B），
   同时保证分块数足够多、流水能被填满。可在 4096 ~ 16384 之间按实测调优。

6. **对齐快路径 + 尾块安全**
   整块（`count == TILE_LENGTH`，16 KB，天然 32 B 对齐）走 `DataCopy` 快路径；
   只有每个核的最后一块可能不对齐，走 `DataCopyPad`，因此任意 shape
   （含奇数元素数）都能正确处理，而绝大多数搬运仍走对齐路径。

7. **Tiling 只读一次**
   核函数在 `Init` 中把 Tiling 字段读入标量寄存器，循环体内不再访问 GM。

该算子是纯**访存受限（memory-bound）**算子：计算强度仅为每 4 字节访存 1 次
向量运算，因此优化目标是把 HBM 带宽跑满，上述 2 ~ 6 点都服务于这一目标。

## 4. 适用环境

| 项 | 要求 |
| --- | --- |
| 硬件 | 昇腾 NPU，Atlas A2 训练系列（默认 `--npu-arch=dav-2201`）；Atlas A5 系列用 `--arch dav-3510` |
| 软件 | CANN 工具包（含 ASC 编译器，提供 `find_package(ASC)`），已执行 `set_env.sh` |
| 构建 | CMake ≥ 3.16，支持 C++17 的编译器，GNU Make |
| 验证 | Python 3 + NumPy |
| 架构 | `CMakeLists.txt` 自动适配 `aarch64-linux` / `x86_64-linux` 两种 CANN 目录布局 |

## 5. 编译命令

```bash
# 1) 配置 CANN 环境（路径按实际安装位置调整）
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 2) 构建（默认 Atlas A2 / dav-2201）
bash build.sh

# 其他常用用法
bash build.sh -j8                  # 指定编译线程数
bash build.sh --arch dav-3510      # Atlas A5 系列
bash build.sh --no-vrsqrt          # 改用 Sqrt + Reciprocal 的等价向量实现
bash build.sh --clean              # 清理 build/
bash build.sh --run                # 编译后立即跑端到端测试
```

等价的手工命令：

```bash
mkdir -p build && cd build
cmake .. -DNPU_ARCH=dav-2201 -DUSE_VRSQRT=ON
cmake --build . -- -j8
```

产物：`build/inplace_rsqrt`（直调可执行文件）。

## 6. 验证方法

### 6.1 一键端到端测试

```bash
bash scripts/run_test.sh            # 含编译
bash scripts/run_test.sh --skip-build
```

脚本对 4 组 shape 依次「生成数据 → 运行核函数 → 精度验证」：

| 用例 | shape | 元素数 | 覆盖点 |
| --- | --- | --- | --- |
| 1 | `[2, 16, 256, 1024]` | 8388608 | 16 MB，多核满载，全对齐快路径 |
| 2 | `[4, 8, 64, 1000]` | 2048000 | 尾块非 `TILE_LENGTH` 整数倍 |
| 3 | `[1, 3, 17, 999]` | 50949 | 奇数长度、非 32 B 对齐，走 `DataCopyPad` |
| 4 | `[1, 1, 1, 1]` | 1 | 单元素边界 |

### 6.2 手工分步验证

```bash
cd build
python3 ../scripts/gen_data.py 2 16 256 1024        # 生成 input/ 与 output/golden*
./inplace_rsqrt 2 16 256 1024 0                     # 最后一个参数 0 = 不做性能测量
python3 ../scripts/verify_result.py output/output.bin output/golden.bin output/golden_fp32.bin
```

### 6.3 判定标准

标杆在 `float32` 下计算 `1/sqrt(x)` 后截断到 `float16`，验证脚本按**相对误差**判定：

- 最大相对误差 ≤ `4e-3`
- 平均相对误差 ≤ `1e-3`
- 输出不含 `NaN` / `Inf`

`vrsqrt` 在 `float16` 上的硬件精度约 `2^-11 ≈ 4.9e-4`，叠加 `float16` 自身的表示
误差（约 `4.9e-4`），上述阈值即对应「硬件精度内正确」。
数据生成时还掺入了 `1.0 / 4.0 / 0.25 / 16.0 / 0.0625 / 100.0` 等可精确验证的样本点。

## 7. 性能测量

```bash
bash scripts/bench.sh            # 每个 shape 迭代 100 次
bash scripts/bench.sh 200        # 自定义迭代次数
```

测量方式：预热 5 次后连续下发 N 次核函数、再做一次流同步，取平均单次耗时，
避免把 Host 下发开销和单次同步开销摊进每次迭代；有效访存量按
`2 × N × 2 B`（每元素读一次写一次）计算，得到有效带宽 `GB/s`。
可执行文件也可单独测：`./inplace_rsqrt N4 N3 N2 N1 100`。

结果记录（在目标 NPU 上执行 `scripts/bench.sh` 后填写）：

| shape | 元素数 | 数据量 | avg(us) | 有效带宽 GB/s |
| --- | --- | --- | --- | --- |
| `[1, 4, 64, 1024]` | 262144 | 0.5 MB | | |
| `[1, 16, 128, 1024]` | 2097152 | 4 MB | | |
| `[2, 16, 256, 1024]` | 8388608 | 16 MB | | |
| `[8, 16, 256, 1024]` | 33554432 | 64 MB | | |

> 说明：本工程的代码在无昇腾 NPU 的开发机上编写，**尚未在 NPU 上编译与实测**，
> 上表留空待在 NPU 环境执行 `scripts/bench.sh` 后填入。
> 由于算子访存受限，大 shape（≥ 16 MB）下的有效带宽应接近该设备 HBM 的实测峰值；
> 小 shape 下核函数下发开销占比升高，`avg(us)` 会趋于常数下限。
> 需要更细粒度的分析可用 `msprof op ./inplace_rsqrt ...` 查看
> `MTE2 / Vector / MTE3` 的流水占用与 `aic_mte2_ratio` 等指标。

## 8. 注意事项

- `rsqrt` 要求输入为正数；`gen_data.py` 生成的数据全部为正。
- 算子是原位的：`build/output/output.bin` 是执行后从同一块显存回读的结果，
  重复执行会在上一次的结果上继续计算，因此性能测量在单独的缓冲上进行。
- 若 `shape` 参数与 `input/input_self.bin` 的实际大小不一致，Host 侧会给出
  告警并以文件大小为准，避免误判。
