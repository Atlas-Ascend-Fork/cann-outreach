# Atanh 自定义算子工程（Ascend C）

基于 Ascend C 框架实现的逐元素反双曲正切算子 `Atanh`，单输入单输出，4 维 Shape、float16、ND 格式。

## 1. 算子功能

数学表达式：

\[
y = \operatorname{atanh}(x) = \frac{1}{2}\ln\frac{1+x}{1-x}, \qquad |x| < 1
\]

Kernel 侧采用上式（而非直接调用库函数）实现，等价于 `numpy.arctanh`。

| 项 | 名称 | Shape | 数据类型 | 数据格式 | 说明 |
| --- | --- | --- | --- | --- | --- |
| 输入 | `x` | `[N4, N3, N2, N1]` | float16 | ND | 4 维、各维为正整数 |
| 输出 | `y` | `[N4, N3, N2, N1]` | float16 | ND | 与输入 shape、dtype 完全一致 |

- 逐元素映射，不支持广播、不支持多输入、无属性参数。
- ND 格式下张量为连续排布，故 4 维 Shape 在核内展平为 1 维按元素处理（`totalLength = N4*N3*N2*N1`）。
- 特殊值语义（与 IEEE 754 / `numpy.arctanh` 一致）：
  - `x = 0` → `y = 0`；`x = -0` → `y = +0`（公式路径下负零符号不保持）
  - `x = ±1` → `y = ±inf`
  - `|x| > 1` → `y = NaN`
  - `x = NaN` → `y = NaN`
- 精度通路：float16 输入在核内 `Cast` 到 float32，除法与自然对数全部在 float32 域完成，最后 `Cast` 回 float16（就近舍入）。这样处理是因为 `(1+x)/(1-x)` 在 `x` 接近 ±1 时会远超 float16 上限 65504，半精度域内直接计算会溢出为 `inf`。

## 2. 目录结构

```
atanh/
├── op_host/
│   ├── atanh.cpp            # Host 侧：TilingFunc / InferShape / InferDataType / 算子原型注册
│   └── atanh_tiling.h       # TilingData 结构定义（totalLength / blockLength / tileLength）
├── op_kernel/
│   └── atanh.cpp            # Kernel 侧：Ascend C 三级流水实现 + 核函数入口 atanh
├── scripts/
│   ├── check_env.sh         # 编译/验证环境检查
│   ├── test_atanh.py        # 测试入口：cpu（公式与精度自检）/ npu（msopst ST）
│   ├── verify_result.py     # numpy 参考实现：gen 生成数据 / check 比对结果
│   ├── run_st_test.sh       # msopst 上板 ST 流程封装
│   └── atanh_case.json      # msopst 测试用例（4 组 4 维 float16 用例）
├── build.sh                 # 构建入口：环境校验 → CMake 编译 → 打包 custom_opp_*.run
├── CMakeLists.txt           # 构建配置：liboptiling.so（Host）+ atanh.o（Kernel）
└── README.md                # 本文件
```

## 3. 适用环境

| 项 | 要求 |
| --- | --- |
| 操作系统 | Linux（aarch64 / x86_64），Ascend 驱动与固件已安装 |
| CANN | CANN 8.0 及以上（含 `compiler/ccec_compiler`、`ops/inc`、`ops/kernel/inc`、`msopst`） |
| 目标芯片 | `Ascend910B3`（默认）、`Ascend910B1/B2/B4`、`Ascend910_93`、`Ascend310P3`、`Ascend310B` |
| 构建工具 | cmake ≥ 3.10、g++（C++17）、make |
| 验证依赖 | python3 + numpy（CPU 参考验证）；昇腾 NPU + msopst（上板验证） |

工程内 `op_host/atanh.cpp` 的 `AICore().AddConfig(...)` 已注册 `ascend910b`、`ascend910_93`、`ascend310p`、`ascend310b` 四类配置，如目标芯片不在其中需同步增删。

## 4. 编译

```bash
# 0) 建议先检查环境
bash scripts/check_env.sh

# 1) 默认 CANN 路径 /usr/local/Ascend/ascend-toolkit/latest，默认芯片 Ascend910B3
bash build.sh

# 2) 指定 CANN 软件包路径
bash build.sh /usr/local/Ascend/ascend-toolkit/latest

# 3) 指定目标芯片
SOC_VERSION=Ascend310P3 bash build.sh
```

构建产物：

| 产物 | 路径 |
| --- | --- |
| Host tiling 动态库 | `build/op_tiling/lib/liboptiling.so` |
| Kernel 目标文件 | `build/op_impl/ai_core/tbe/kernel/<SoC>/atanh.o` |
| 自定义算子安装包 | `build_out/custom_opp_<os>_<arch>.run` |

`build/`、`build_out/` 为编译过程生成，交付目录中不包含。

也可以手动调用 CMake：

```bash
mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Release \
      -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest \
      -DSOC_VERSION=Ascend910B3 ..
make -j
```

## 5. 部署

```bash
./build_out/custom_opp_<os>_<arch>.run                        # 安装到默认 OPP 目录
./build_out/custom_opp_<os>_<arch>.run --install-path=<path> # 安装到指定目录
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

## 6. 验证方法

按由浅到深三步执行，前两步不依赖 NPU：

**第 1 步：CPU 参考验证（无需 NPU）**

```bash
python3 scripts/test_atanh.py --mode cpu
```

检查三件事：`0.5*ln((1+x)/(1-x))` 与 `numpy.arctanh` 在 float32 域内是否等价（绝对误差 ≤ 1e-6 与相对误差 ≤ 1e-5 双判据，避免 `|x|` 极小时相对误差失真）；两者舍入到 float16 后的差异是否在 1 ulp 量级（相对差 ≤ 2e-3）；`x=0 / x=±1 / |x|>1` 的特殊值语义是否正确。

**第 2 步：numpy 独立比对（针对已有 bin 结果）**

```bash
# 生成 4 维测试输入（取值范围落在 (-1, 1) 内）
python3 scripts/verify_result.py gen --shape 8 16 32 64 --outdir ./data

# 比对算子输出（bin 由 msopst 结果目录或自定义驱动产生）
python3 scripts/verify_result.py check --x ./data/x.bin --out ./data/y.bin --shape 8 16 32 64
```

采用「绝对误差 + 相对误差」双判据（默认 `rtol=1e-2, atol=1e-3`），并对 `±inf / NaN` 单独比对，避免 NaN 参与数值比较。

**第 3 步：上板 ST 验证（需要 NPU 与已安装的算子包）**

```bash
python3 scripts/test_atanh.py --mode npu --soc Ascend910B3
# 或
bash scripts/run_st_test.sh Ascend910B3
```

`scripts/atanh_case.json` 提供 4 组用例，覆盖小 shape（`[2,3,4,5]`，含非 32B 对齐尾块）、贴近定义域边界（取值 ±0.99）、中等规模（`[8,16,32,64]`）与末维较大（`[1,1,16,1024]`）等场景。`run_st_test.sh` 在 msopst 结束后还会尝试用 `verify_result.py` 对结果目录中的 bin 数据做一次独立复核。

若 msopst 侧未提供 Atanh 的比对基准（自定义算子的常见情况），则以本工程 `verify_result.py` 对结果目录中 `input_*.bin / output_*.bin` 的 numpy 复核结论为准（注意 `--shape` 需与对应用例一致）。

## 7. 实现说明

**Tiling 切分（`op_host/atanh.cpp`）**

1. 由输入 OriginShape 求元素总数 `totalLength`，校验为正且不超过 uint32 范围；
2. 从 `PlatformAscendC` 取 AI Core 核数与 UB 大小，取不到时兜底 8 核 / 192KB；
3. 核间：`blockLength = AlignUp(ceil(totalLength/coreNum), 16)`，`blockDim = ceil(totalLength/blockLength)`，小数据量时自动收缩核数避免空核；
4. 核内：`tileLength = min(UB / 24 bytes, 4096)`，按 32B 对齐（16 元素）后下限 512，且不超过 `blockLength`；
5. `SetTilingKey(1)`，workspace 大小为 0。

UB 预算（每元素 24 字节）：float16 输入队列 2 buffer（4B）+ float16 输出队列 2 buffer（4B）+ 4 个 float32 中间量 buffer（16B）。默认 `tileLength = 4096` 时显式占用约 96KB，为 UB 留出约一半余量，供 `Ln` 等 float32 超越函数在内部实现中可能额外申请的临时空间。

**Kernel 流水（`op_kernel/atanh.cpp`）**

`CopyIn`（HBM→UB，`DataCopyPad` 支持非 32B 对齐尾块）→ `Compute` → `CopyOut`（UB→HBM），输入/输出队列各 2 buffer 做 ping-pong。单 tile 内的计算序列：

1. `Cast`：float16 → float32
2. `Adds(num, x, 1.0)`：`1 + x`
3. `Muls(den, x, -1.0)` + `Adds(den, den, 1.0)`：`1 - x`
4. `Div(ratio, num, den)`：`(1+x)/(1-x)`，`den = 0` 得 `±inf`、`den < 0` 得负值
5. `Ln(num, ratio)`：自然对数（`num` 在除法后复用为该结果 buffer）
6. `Muls(num, num, 0.5)`
7. `Cast`：float32 → float16（`CAST_RINT` 就近舍入）

尾块长度按实际剩余元素计算（`coreLength - offset`），每核仅处理自身区间，最后一个核的数据量可能小于 `blockLength`。

## 8. 已知限制与状态说明

- 仅支持 float16 / 4 维 / ND；2 维、3 维、5 维输入会在 `InferShape` 阶段被拒绝，float32 输入会在 `InferDataType` 与 Tiling 阶段被拒绝。
- 计算通路为 float32，`x` 极接近 ±1 时输出量级较大但仍在 float16 表示范围内；`x = ±1` 的 `±inf` 与 `|x|>1` 的 `NaN` 依赖 AI Core 上 float32 除法与 `Ln` 的 IEEE 语义，若目标芯片对除零采用饱和处理，该边界行为需实测确认。
- `x` 极接近 0（如 1e-4 量级）时，`(1+x)/(1-x)` 与 1 的差值在 float32 中仍有约 7 位有效数字，绝对误差在 1e-7 量级，相对误差会随 `x` 变小而增大；比对时建议以 `atol` 兜底，`verify_result.py` 已按该方式处理。
- **状态说明**：本次交付为工程文件，未在本地环境执行编译、运行或测试，`build.sh` / `scripts` 中的命令与参数按 CANN 自定义算子工程惯例编写，实际编译与上板结果需在安装 CANN 的 Linux + NPU 环境验证。
