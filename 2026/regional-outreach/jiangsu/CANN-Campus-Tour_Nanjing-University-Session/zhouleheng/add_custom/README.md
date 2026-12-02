# add_custom 算子

基于 **Ascend C** 编程语言实现的逐元素加法自定义算子：对两个输入张量 `x`、`y` 做逐元素相加，
输出结果张量 `z`，数学表达式为

```
z = x + y
```

---

## 1. 算子功能

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom` |
| 计算表达式 | `z = x + y`（逐元素相加） |
| 输入 `x` | 张量，2 维 shape `[N2, N1]`，数据类型 `float16`，数据格式 `ND` |
| 输入 `y` | 张量，2 维 shape `[N2, N1]`，数据类型 `float16`，数据格式 `ND`，必须与 `x` 形状一致 |
| 输出 `z` | 张量，shape 与 `x` 一致，数据类型 `float16`，数据格式 `ND` |
| 计算约束 | 不支持广播；`x`、`y` 必须同为 2 维且各维长度相等；输出 dtype 由输入推导 |
| 内部切分 | 支持空张量、`N1` 非 32B 对齐、单行/单列等边界场景 |

---

## 2. 适用环境

| 项目 | 要求 |
| --- | --- |
| 硬件平台 | Atlas A2 训练/推理产品（`Ascend910B1`/`910B2`/`910B3`/`910B4`）、`Ascend910_93` |
| 软件依赖 | CANN Toolkit **7.0 及以上**（推荐 8.0 系列），需含 `compiler/tikcpp` 与内核编译器 |
| 操作系统 | Ubuntu 20.04 / 22.04（x86_64 或 aarch64） |
| 编译工具 | gcc ≥ 7.3、cmake ≥ 3.16、make |
| 脚本依赖 | Python 3.7+、numpy（仅 `scripts/` 下的数据生成与校验脚本需要；`scripts/verify_tiling.py` 不依赖设备） |

环境变量：编译前需保证 `ASCEND_HOME_PATH` 指向 CANN 开发包根目录（通常由 `set_env.sh` 设置）。
若目标芯片为 310P，请在编译时指定 `--soc Ascend310P3`。

---

## 3. 目录结构

```
add_custom/
├── op_host/                          # Host 侧：算子原型、推导与 tiling
│   ├── add_custom.cpp                # 算子原型注册 + InferShape/InferDataType + TilingFunc
│   └── add_custom_tiling.h           # tiling 数据结构定义与注册
├── op_kernel/                        # Kernel 侧：AI Core 实现
│   └── add_custom.cpp                # 核间切分 + 核内分块 + 双缓冲 + Add 向量计算
├── scripts/                          # 辅助脚本与验证脚本
│   ├── env_setup.sh                  # CANN 环境准备（source 执行）
│   ├── gen_data.py                   # 生成 x/y 输入数据与 z 基准结果
│   ├── verify_tiling.py              # tiling 切分逻辑离线校验（不需要设备）
│   ├── verify_result.py              # 算子输出与基准结果的逐元素比对
│   └── run_test.sh                   # 验证入口：tiling 校验 → 造数 → 执行 → 比对
├── build.sh                          # 构建入口
├── CMakeLists.txt                    # 构建配置
└── README.md                         # 本文档
```

---

## 4. 编译命令

### 4.1 推荐方式：`build.sh`

```bash
cd add_custom

# 准备 CANN 环境（source 才能把环境变量带回当前 shell）
source scripts/env_setup.sh              # 或 source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 构建（默认 Ascend910B1、Release、并行度为 CPU 核数）
./build.sh

# 常用选项
./build.sh --soc Ascend910B1 --clean -j 8
./build.sh --ascend-home /usr/local/Ascend/ascend-toolkit/latest
./build.sh --help
```

构建产物：

| 产物 | 路径 | 说明 |
| --- | --- | --- |
| Host 动态库 | `build/libadd_custom.so` | 算子原型 + Shape/Dtype 推导 + Tiling 实现 |
| Kernel 目标文件 | `build/op_kernel/add_custom.o` | AI Core 侧目标文件（需 CANN 内核编译器） |

> 若拷贝后脚本丢失可执行权限，先执行：`chmod +x build.sh scripts/*.sh`（或直接用 `bash build.sh`）。

### 4.2 直接使用 CMake

```bash
cmake -S . -B build \
      -DCMAKE_BUILD_TYPE=Release \
      -DASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest \
      -DASCEND_SOC_VERSION=Ascend910B1
cmake --build build -j 8
```

CMake 可配置项：

| 选项 | 默认值 | 说明 |
| --- | --- | --- |
| `ASCEND_HOME_PATH` | 环境变量 / `/usr/local/Ascend/ascend-toolkit/latest` | CANN 开发包根目录 |
| `ASCEND_SOC_VERSION` | `Ascend910B1` | 目标芯片型号，决定 AI Core 架构（910B/910_93 → `dav-c220`，310P → `dav-m300`） |
| `ADD_CUSTOM_BUILD_KERNEL` | `ON` | 关闭后仅构建 Host 侧动态库 |

清理构建产物：`rm -rf build/`（构建产物不属于交付内容）。

---

## 5. 验证方法

验证流程分三层，可按需组合执行。

### 5.1 Tiling 切分逻辑离线校验（无需设备）

`scripts/verify_tiling.py` 复算了 Host 侧 `TilingFunc` 的切分算法与 Kernel 侧 `Process` 的循环方式，
在多种 shape / 核数 / UB 容量组合下检查：

1. `blockDim` 落在 `[1, coreNum]` 内，且 `blockDim * perCoreLength >= totalLength`；
2. `perCoreLength`、`tileLength` 均按 16 个 `float16` 元素（32B）对齐且非零；
3. `tileNum * tileLength >= perCoreLength`；
4. 全部 AI Core 的处理区间互不重叠、无空洞，覆盖元素数恰好等于 `N2 * N1`。

```bash
python3 scripts/verify_tiling.py
# 预期输出: [verify_tiling] 结果: PASS
```

### 5.2 测试数据准备

```bash
python3 scripts/gen_data.py --n2 32 --n1 1024 --seed 2024 --out-dir artifacts
```

生成 `artifacts/x.bin`、`artifacts/y.bin`（输入）与 `artifacts/z_golden.bin`（基准结果），
均为 `float16`、`ND`、行优先连续存放的 2 维 `[32, 1024]` 张量数据。

### 5.3 结果比对

```bash
# 仅准备数据并完成 tiling 校验（不依赖设备）
./scripts/run_test.sh --n2 32 --n1 1024

# 端到端：执行算子后比对
./scripts/run_test.sh --n2 32 --n1 1024 --runner /path/to/add_custom_runner
```

`--runner` 需为可执行程序，接口约定为：

```
<runner> <x.bin> <y.bin> <z.bin> <N2> <N1>
```

即按 2 维 shape 读取两个 `float16` 输入文件，执行 `add_custom` 后将结果写入 `z.bin`。

判定标准（`scripts/verify_result.py`）：

| 指标 | 说明 |
| --- | --- |
| 元素个数 | 输出与基准必须一致，否则直接失败 |
| 最大绝对误差 | 打印 `max|z - z_golden|`，`float16` 单次加法误差量级约为 1 ulp |
| 容差 | 默认 `atol = 2e-2`、`rtol = 1e-3`，可通过 `--atol/--rtol` 调整 |
| 结论 | 超差元素个数为 0 输出 `PASS` 并返回 0，否则输出 `FAIL` 并返回 1 |

---

## 6. 实现要点

### 6.1 Host 侧（`op_host/`）

- **算子原型**：`AddCustom` 注册输入 `x`、`y` 与输出 `z`，均为 `DT_FLOAT16` + `FORMAT_ND`，
  `InferShape` 输出 shape 直接取输入 shape，`InferDataType` 输出 dtype 取输入 dtype。
- **合法性校验**：`TilingFunc` 校验输入非空、维度为 2、`x` 与 `y` 形状一致、维度非负、
  元素总数不超过 `uint32` 可表示范围。
- **tiling 计算**：
  - `blockDim = min(ceil(totalLength / 16), coreNum)`，shape 很小时不铺满所有 AI Core；
  - `perCoreLength = AlignUp(ceil(totalLength / blockDim), 16)`，保证 `blockDim * perCoreLength >= totalLength`；
  - 单 tile 元素上限取 `min(8192, UB / (3 队列 × 2 缓冲 × 2B))` 并对齐到 16，
    由此得到 `tileLength` 与 `tileNum = ceil(perCoreLength / tileLength)`。
- **workspace**：逐元素加法无需额外 workspace，`workspaceSizes[0] = 0`。

### 6.2 Kernel 侧（`op_kernel/`）

- **核间切分**：第 `i` 个核处理起点 `i * perCoreLength`，长度
  `min(perCoreLength, totalLength - i * perCoreLength)`，最后一个核自动截断，天然支持元素总数非整除。
- **核内分块**：按 `tileLength` 循环，末块长度取剩余元素数，`offset` 累加直至达到本核 `blockLength`。
- **流水**：`TQue<QuePosition::VECIN, 2>` / `TQue<QuePosition::VECOUT, 2>` 双缓冲，
  `CopyIn → Compute → CopyOut` 由队列的 `EnQue/DeQue` 驱动 Ping-Pong。
- **非对齐搬运**：GM ↔ UB 使用 `DataCopyPad`，支持 `N1` 非 32B 对齐的尾部数据，
  避免因 shape 不整除而对 `N1` 提出额外对齐要求。
- **计算**：`AscendC::Add` 一次完成一个 tile 的 `z = x + y`。

### 6.3 边界场景

| 场景 | 行为 |
| --- | --- |
| 空张量（`N2 * N1 == 0`） | tiling 全 0、`blockDim = 1`，Kernel 直接返回，不发起搬运 |
| `N1` 非 16 的倍数 | `DataCopyPad` 处理非 32B 对齐尾块，结果仍正确 |
| 元素总数小于一个核的最小粒度 | 只启动 1 个 AI Core |
| 单行或单列（`[1, N]` / `[N, 1]`） | 按一维展开处理，同一套切分逻辑 |

---

## 7. 注意事项

- 交付目录中**不包含**编译产物、缓存、日志与 Git 元数据；`build/`、`artifacts/` 均为构建或验证时生成，可随时删除。
- 本项目未执行 `git init`，也未附带任何 `.git*` 文件。
- 若 CANN 版本的库名与 `CMakeLists.txt` 中的链接列表不符，配置阶段会给出告警，请按实际库名调整。
- `add_custom` 不支持广播，`x` 与 `y` 的 shape 必须完全一致；也不支持非 `float16` 输入。
- 单次向量计算处理元素数上限为 8192，若需更大 tile，请同步调整 `op_host/add_custom.cpp` 中的
  `kMaxTileElem` 与 Kernel 侧 UB 占用。
