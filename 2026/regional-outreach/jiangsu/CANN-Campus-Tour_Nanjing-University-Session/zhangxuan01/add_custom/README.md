# add_custom 算子

基于 **Ascend C** 编程语言实现的逐元素加法算子：对两个输入张量 `x`、`y` 执行逐元素加法，
返回结果张量 `z`，数学公式为

```
z = x + y
```

- 算子名称 / 算子类型：`add_custom` / `AddCustom`
- 数据类型：`float16`（输入、输出一致）
- Shape：2 维，形如 `[N2, N1]`，要求 `x`、`y` 完全同形
- 数据格式：`ND`

## 一、算子功能与规格

| 项 | 说明 |
| --- | --- |
| 输入 `x` | float16，ND，2 维，必需 |
| 输入 `y` | float16，ND，2 维，与 `x` 同形，必需 |
| 输出 `z` | float16，ND，形状与 `x` 相同，`z[i] = x[i] + y[i]` |
| 元素总数 | `totalLength = N2 * N1` |
| Host 侧实现 | 算子原型注册、`InferShape` / `InferDataType`、Tiling 参数计算 |
| Kernel 侧实现 | 多核并行 + 核内双缓冲流水的向量加法 |
| 支持硬件 | Ascend 910B 系列（`ascend910b`） |

实现语义要点：`Add` 为 fp16 向量加法，输入输出均按行主序连续存放；算子不做广播，
要求 `x`、`y` 形状一致，Host 侧 `InferShape` 与 Tiling 均会校验。

## 二、工程目录结构

```
add_custom/
├── op_host/
│   ├── add_custom.cpp          # Host 侧：算子原型注册、InferShape / InferDataType、TilingFunc
│   └── add_custom_tiling.h     # Host / Kernel 共享的 Tiling 数据结构（AddCustomTilingData）
├── op_kernel/
│   └── add_custom.cpp          # Kernel 侧：Ascend C 双缓冲流水加法 kernel（入口 add_custom）
├── scripts/
│   ├── golden.py               # 参考实现：numpy 版 z = x + y
│   ├── gen_data.py             # 生成 input_x.bin / input_y.bin / golden_z.bin
│   ├── verify_result.py        # 算子输出与 golden 逐元素比对，输出 PASS / FAIL
│   ├── aclnn_add_custom.cpp    # aclnn 单算子调用程序（端到端执行算子）
│   └── run_test.sh             # 一键验证编排：生成数据 -> 调用算子 -> 比对结果
├── build.sh                    # 构建入口
├── CMakeLists.txt              # 构建配置（CANN 算子工程 ASC CMake 框架）
└── README.md                   # 本文件
```

## 三、适用环境

| 项 | 要求 |
| --- | --- |
| 操作系统 | Linux（aarch64 / x86_64） |
| CANN Toolkit | 8.0 及以上，需包含算子工程编译框架 `compiler/tikcpp/ascendc_kernel_cmake` |
| AI 处理器 | Ascend 910B 系列（其它型号见第六节说明） |
| 构建工具 | CMake >= 3.16、GCC >= 7.3 |
| 验证依赖 | Python 3.7+、numpy；端到端验证需可访问的 NPU 设备 |

构建前需加载 CANN 环境变量（`build.sh` 会自动尝试 source）：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

## 四、编译命令

在工程根目录执行：

```bash
# 默认：目标芯片 ascend910b，CANN 路径取 ASCEND_HOME_PATH，产物在 ./build
./build.sh

# 指定 CANN 安装路径与并行度
./build.sh -c /usr/local/Ascend/ascend-toolkit/latest -j 8

# 指定目标 AI 处理器系列（需与 op_host/add_custom.cpp 的 AddConfig 一致）
./build.sh -t ascend910b

# 指定构建目录
./build.sh -b ./build_out

# 查看帮助
./build.sh -h
```

`build.sh` 实际执行的两步等价命令：

```bash
cmake -S . -B build \
      -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest \
      -DASCEND_COMPUTE_UNIT=ascend910b \
      -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 8
```

编译产物为算子 run 包，输出在构建目录（默认 `./build`）下；安装方式：

```bash
./build/custom_opp_*.run --quiet
```

## 五、验证方法

### 5.1 一键验证（推荐）

```bash
./build.sh                                # 1. 编译
./build/custom_opp_*.run --quiet          # 2. 安装算子包
bash scripts/run_test.sh                  # 3. 生成数据 -> 执行算子 -> 比对结果
```

`run_test.sh` 支持指定形状，例如 `bash scripts/run_test.sh 16 1024`；中间产物统一写入
`build/test/`（`input_x.bin`、`input_y.bin`、`golden_z.bin`、`output_z.bin`），不污染工程根目录。

执行过程分四步：

1. `scripts/gen_data.py`：生成 float16 输入与 golden 结果；
2. 编译 `scripts/aclnn_add_custom.cpp`（aclnn 单算子调用程序）；
3. 在 NPU 上调用 `aclnnAddCustom` 执行 `z = x + y`，结果写回 `output_z.bin`；
4. `scripts/verify_result.py`：逐元素比对，输出最大误差与 `PASS` / `FAIL`，判定条件为
   `|z - golden| <= atol + rtol * |golden|`（默认 `atol = rtol = 1e-3`）。

### 5.2 分步验证

```bash
# 1) 生成测试数据（默认形状 [8, 2048]）
python3 scripts/gen_data.py --shape 8 2048 --out-dir ./build/test

# 2) 执行算子：读取输入，输出 output_z.bin
#    头文件 aclnn_add_custom.h 与库 libcust_opapi.so 由算子包安装提供，通常位于
#    ${ASCEND_HOME_PATH}/opp/vendors/customize/ 下
g++ -std=c++17 scripts/aclnn_add_custom.cpp -o ./build/test/aclnn_add_custom \
    -I${ASCEND_HOME_PATH}/include -I<aclnn_add_custom.h 所在目录> \
    -L${ASCEND_HOME_PATH}/lib64 -L<libcust_opapi.so 所在目录> \
    -lcust_opapi -lascendcl

./build/test/aclnn_add_custom \
    ./build/test/input_x.bin ./build/test/input_y.bin ./build/test/output_z.bin 8 2048

# 3) 比对结果
python3 scripts/verify_result.py \
    --x ./build/test/input_x.bin --y ./build/test/input_y.bin \
    --golden ./build/test/golden_z.bin --output ./build/test/output_z.bin
```

比对通过时打印：

```
元素个数      : 16384
最大绝对误差  : 0.000000e+00
超出容差元素数: 0
[PASS] add_custom 输出与 golden 一致 (rtol=0.001, atol=0.001)
```

### 5.3 仅生成数据的模式

若算子尚未安装到当前环境，可先只生成数据并打印手动验证步骤：

```bash
bash scripts/run_test.sh -d
```

## 六、实现说明

### 6.1 Tiling 策略（`op_host/add_custom.cpp`）

1. 由输入 `x` 的 `StorageShape` 求 `totalLength = N2 * N1`，并校验 `x`、`y` 元素数一致、
   张量为 2 维、非空、且不超过 32 位寻址范围；
2. 切块：`tileLength` 取 `min(4096, AlignUp(totalLength, 16))`，即不超过 8KB 且按 32B
   （float16 下 16 个元素）对齐；由此得到 `totalTiles = CeilDiv(totalLength, tileLength)`；
3. 多核切分：向量核数取 `GetCoreNumAiv()`（不可用时兜底 8），
   `blockDim = min(coreNum, totalTiles)`、`tilesPerCore = CeilDiv(totalTiles, blockDim)`，
   再折算实际使用的核数，保证不出现空核；
4. 通过 `SaveToBuffer` 下发 `AddCustomTilingData`（`totalLength / tileLength /
   tilesPerCore / totalTiles`），并设置 `blockDim`；逐元素计算无需 workspace（置 0）。

例如 `[8, 2048]`：`totalLength = 16384`、`tileLength = 4096`、`totalTiles = 4`，
在 40 个向量核的 910B 上使用 4 个核、每核 1 块。

### 6.2 Kernel 实现（`op_kernel/add_custom.cpp`）

- **多核并行**：第 `blockIdx` 个核负责 tile 区间 `[blockIdx * tilesPerCore,
  blockIdx * tilesPerCore + tileCount)`，各核处理连续的一段数据，核间无依赖；
- **核内流水**：`TQue` 双缓冲（`BUFFER_NUM = 2`），
  `DataCopy`（GM→UB）→ `Add`（UB 内向量计算）→ `DataCopy`（UB→GM）三段重叠执行，
  由队列的 `EnQue` / `DeQue` 自动插入同步，隐藏搬运时延；
- **尾块处理**：只有最后一块的元素数可能不足 `tileLength`。整块走 `DataCopy`
  （长度天然 32B 对齐、带宽最优）；尾块走 `DataCopyPad`，按字节精确搬运，
  避免读写越界；
- **异常兜底**：若 tiling 参数异常（如空张量），kernel 入口直接返回。

### 6.3 精度说明

算子执行 fp16 向量加法，参考实现用 float32 完成加法后转回 float16，与硬件单次舍入结果
一致；`verify_result.py` 默认使用 `atol = rtol = 1e-3` 作为判定阈值。

## 七、约束与注意事项

- 仅支持 **2 维**、`float16`、`ND` 且 `x`、`y` **同形** 的输入；不满足时 `InferShape`
  或 Tiling 返回失败；
- 本工程当前注册的目标芯片为 `ascend910b`。若需适配其它型号，请同时在
  `op_host/add_custom.cpp` 中追加 `this->AICore().AddConfig("<型号>")`，
  并通过 `./build.sh -t <型号>` 重新编译 Kernel；
- 单次搬入长度上限由 `op_host/add_custom_tiling.h` 中的 `ADD_CUSTOM_TILE_LENGTH`
  （默认 4096 个元素）控制：调大以提升大张量的搬运效率，调小以增加小张量的并行度；
  该值必须保持 32B（16 个 float16 元素）对齐；
- `build/`、`build/test/` 为编译与验证产生的临时目录，交付目录中不包含这些产物，
  也不包含 `.git/`、`.gitignore` 等 Git 元数据。
