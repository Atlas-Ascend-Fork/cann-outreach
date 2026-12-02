# add_custom Ascend C 算子工程

## 1. 算子概述

`add_custom` 是一个 Ascend C 自定义算子，对两个形状相同的二维张量执行逐元素加法：

```text
z = x + y
```

| 项目 | 说明 |
| --- | --- |
| 算子类型（OpType） | `AddCustom` |
| 核函数名（Kernel） | `add_custom` |
| 数学公式 | `z = x + y` |
| 输入 | `x`、`y`，均为 2 维张量，形状 `[N2, N1]` |
| 输出 | `z`，形状 `[N2, N1]` |
| 数据类型 | `float16`（半精度浮点） |
| 数据格式 | `ND` |
| 内存布局 | 行优先、连续存储 |
| 广播 | 不支持；`x` 与 `y` 的形状必须完全一致 |
| Workspace | 不需要，大小固定为 0 |

输入输出规格：

| 名称 | 方向 | Shape | Dtype | Format |
| --- | --- | --- | --- | --- |
| `x` | 输入 | `[N2, N1]` | `float16` | `ND` |
| `y` | 输入 | `[N2, N1]` | `float16` | `ND` |
| `z` | 输出 | `[N2, N1]` | `float16` | `ND` |

计算按 IEEE 754 `float16` 语义执行。示例形状包括 `[8, 2048]`、`[1, 1]`、`[3, 17]`、`[16, 1025]`；尾块和非 32 字节对齐长度均在 kernel 中处理。

## 2. 目录结构

工程根目录只包含以下 6 项：

```text
add_custom/
├── op_host/
│   ├── add_custom.cpp          # Host 侧 OpDef、Shape/Dtype 推导、TilingFunc
│   └── add_custom_tiling.h     # TilingData 结构定义与注册
├── op_kernel/
│   └── add_custom.cpp          # Kernel 侧 Ascend C 实现
├── scripts/
│   ├── gen_data.py             # 生成 x/y/golden 测试数据
│   └── verify_result.py        # 比对实际输出与 golden
├── build.sh                    # 编译入口
├── CMakeLists.txt              # CANN Ascend C 算子包构建配置
└── README.md                   # 本文件
```

工程中不包含 `.git/`、`.gitignore`、缓存、编译产物或日志。

## 3. 实现说明

### 3.1 Host 侧

`op_host/add_custom.cpp` 完成以下工作：

1. **算子注册**：通过 `OpDef` 声明 `x`、`y`、`z` 三个 `float16/ND` 张量，注册 `InferShape`、`InferDataType` 和 `TilingFunc`。
2. **Shape/Dtype 推导**：
   - 输出形状直接等于输入 `x` 的形状；
   - 输出数据类型固定为 `float16`。
3. **输入校验**：
   - `x`、`y` 必须是 2 维张量；
   - 两个输入的 shape 必须逐维相等，且维度非负；
   - 两个输入的数据类型必须是 `float16`；
   - 元素总数必须能由 `uint32_t` 表示，并预留 16 个元素的对齐余量。
4. **多核切分**：
   - 将二维张量展平为长度 `totalLength = N2 * N1` 的一维连续数据；
   - 从平台信息中查询 AIV 核数，并结合总元素数确定实际 `blockDim`；
   - 每个核处理的标称长度为 `blockLength`，按 16 个 `float16`（32 字节）向上对齐，保证每个核的起始地址满足 `DataCopy` 对齐要求；
   - 选择不会产生空核的最大分核数；
   - 每个核的 UB tile 长度 `tileLength = min(4096, blockLength)`，最后一个核的实际长度可以小于 `blockLength`。
5. **TilingData**：

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `totalLength` | `uint32_t` | 张量元素总数 |
| `blockLength` | `uint32_t` | 每个核的标称元素数，32 字节对齐 |
| `tileLength` | `uint32_t` | 单个 UB tile 的元素数，不超过 4096 |

Workspace 大小设置为 0。`TilingFunc` 对空 tensor 也会给出合法的 `blockDim = 1`，且 `totalLength`、`blockLength` 均为 0，kernel 直接返回。

### 3.2 Kernel 侧

`op_kernel/add_custom.cpp` 使用 Ascend C 的 `TPipe`、`TQue` 和 `GlobalTensor`：

- 每个核根据 `blockIdx * blockLength` 计算自己的全局内存偏移和实际处理长度；
- 输入 `x`、`y` 和输出 `z` 分别使用三个 `TQue`，深度为 2，实现 double buffering；
- 数据流水：

```text
GM(x/y) --DataCopy/DataCopyPad--> UB --Add--> UB --DataCopy/DataCopyPad--> GM(z)
             MTE2                         Vector                  MTE3
```

- 完整 32 字节对齐的 tile 使用 `DataCopy`；
- 存在不足一个完整 tile 的尾部时，使用 `DataCopyPad` 按实际字节数搬运，避免越界读写；
- 计算使用 `AscendC::Add`，输入输出均为 `half`；
- 每个核的循环次数由 `coreLength` 和 `tileLength` 计算，最后一个核不足一个 tile 时也能正确处理。

以 `[8, 2048]` 为例，`totalLength = 16384`。若平台有 8 个 AIV 核，每个核处理 2048 个元素，`tileLength = 2048`，每个核执行 1 个 tile；若只有 1 个核，则 `tileLength = 4096`，共执行 4 个 tile。

## 4. 适用环境

### 4.1 硬件

工程的 `OpDef` 中注册了以下产品配置：

| `AddConfig` | 产品系列 |
| --- | --- |
| `ascend910b` | Atlas A2 训练/推理系列产品 |
| `ascend910_93` | Atlas A3 训练/推理系列产品 |
| `ascend310b` | Atlas 200I/500 A2 推理产品 |

实际可运行的 SoC 以已安装 CANN 版本和 `npu_op_package` 的支持列表为准。只编译单一目标时，可通过 `--soc` 指定，减少编译时间。

> 本 kernel 使用 `DataCopyPad` 处理尾部非对齐搬移。该接口在 Atlas A2、Atlas A3 和 Atlas 200I/500 A2 上受支持，在 `ascend310p` 和更早的 Atlas 910 上不受支持，因此工程没有把这两个平台列入 `AddConfig`。若需运行在 310P/910 上，需要把尾部处理替换为对齐 `DataCopy` 加掩码或标量实现。

### 4.2 软件

- CANN：需要包含 Ascend C 算子开发组件和 `ASC` CMake 包的新版本 CANN，建议 CANN 8.5.RC1 或更高版本（9.x 亦可）。
- CMake >= 3.16。
- Bash、GNU Make 或 Ninja。
- 支持 C++17 的 Host 编译器。
- Python >= 3.8，NumPy（仅测试数据生成/结果校验需要）。

> 本工程的 `CMakeLists.txt` 使用 `find_package(ASC)` 以及 `npu_op_package`、`npu_op_code_gen`、`npu_op_library`、`npu_op_kernel_library`、`npu_op_package_add` 等当前 CANN 算子包构建接口。如果课程/服务器环境使用更早的 `msopgen` 工程模板，`op_host/` 和 `op_kernel/` 中的算子源码可以直接复用，只需按旧模板改写构建文件。

### 4.3 编译前加载环境

```bash
source /usr/local/Ascend/cann/set_env.sh
# 或按实际安装路径：
# source ${HOME}/Ascend/cann/set_env.sh
```

`build.sh` 会检查 `ASCEND_HOME_PATH`；如果尚未设置，会尝试常见的 CANN 安装路径。

## 5. 编译

### 5.1 使用 build.sh（推荐）

```bash
cd add_custom
chmod +x build.sh
./build.sh --soc ascend910b
```

只编译 Ascend 910B 目标。若需要一次编译多个目标：

```bash
./build.sh --soc ascend910b,ascend910_93 --jobs 16
```

不传 `--soc` 时，使用 `CMakeLists.txt` 中默认的三个目标。

参数说明：

| 参数 | 说明 |
| --- | --- |
| `--soc SOC` | 目标 SoC，多个值用逗号分隔；覆盖 `ASCEND_COMPUTE_UNIT` |
| `--vendor NAME` | 自定义算子包/vendor 名称，默认 `customize` |
| `--jobs N` | 并行编译任务数，默认为在线 CPU 数 |
| `--clean` | 配置前删除 `build/` 目录 |
| `--help` | 显示帮助 |

构建成功后，脚本会打印 `.run` 包路径，通常在：

```text
build/custom_opp_*.run
```

### 5.2 直接使用 CMake

```bash
cmake -S . -B build \
  -Dpackage_name=customize \
  -DASCEND_COMPUTE_UNIT=ascend910b

cmake --build build --target binary --parallel 8
cmake --build build --target package --parallel 8
```

`binary` 目标编译 AI Core kernel，`package` 目标生成安装包。不要只执行 `binary`，否则不会得到可部署的 `.run` 文件。

### 5.3 安装

```bash
./build/custom_opp_*.run
```

安装到当前 CANN 环境的自定义算子目录。安装完成后，新开终端或重新执行 `source ${ASCEND_HOME_PATH}/set_env.sh`，使算子库路径生效。

## 6. 验证方法

> 本工程只交付源码和脚本，不包含编译产物；以下命令需在已准备好 CANN/NPU 的环境中执行。

### 6.1 生成测试数据和 golden

```bash
python3 scripts/gen_data.py \
  --shape 8 2048 \
  --output-dir ./data
```

输出：

```text
data/
├── x.bin        # float16, 行优先
├── y.bin        # float16, 行优先
├── golden.bin   # z = x + y, float16
└── meta.json    # shape、dtype、tolerance 等元数据
```

随机种子默认固定为 2026，便于复现。`--value-range` 可控制采样范围，默认 `[-10, 10)`。

### 6.2 执行算子并保存 z.bin

安装自定义算子包后，通过生成的 ACLNN 单算子接口 `aclnnAddCustom` 执行算子。示意流程如下（具体签名以构建生成的 `aclnn_add_custom.h` 为准）：

```cpp
uint64_t workspaceSize = 0;
aclOpExecutor *executor = nullptr;
aclnnAddCustomGetWorkspaceSize(x, y, z, &workspaceSize, &executor);

void *workspace = nullptr;
if (workspaceSize > 0) {
    aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
}
aclnnAddCustom(workspace, workspaceSize, executor, stream);
aclrtSynchronizeStream(stream);
```

其中 `x`、`y`、`z` 均为 `float16`、`ND`、形状 `[N2, N1]` 的 `aclTensor`。将设备上的 `z` 使用 `aclrtMemcpy` 拷回 Host，并以行优先顺序保存为 `data/z.bin`；文件必须恰好包含 `N2 * N1` 个 little-endian `float16` 值，不能包含额外头信息。

也可以将本算子接入已有框架适配流程，只要最终导出的 `z.bin` 满足上述格式即可。

### 6.3 比对结果

```bash
python3 scripts/verify_result.py \
  --data-dir ./data \
  --actual ./data/z.bin
```

通过时输出：

```text
[verify] shape=[8, 2048], expected_elements=16384
[verify] golden=...
[verify] actual=...
[verify] elements=16384, mismatches=0
[verify] max_abs_error=...
[verify] tolerance: atol=0.001, rtol=0.001
[verify] PASS
```

失败时脚本返回非零退出码，并打印前若干个不匹配元素的位置、实际值、golden 值和绝对误差。

默认容差为 `rtol = 1e-3`、`atol = 1e-3`；可在生成数据或校验时调整：

```bash
python3 scripts/verify_result.py --data-dir ./data --actual ./data/z.bin \
  --rtol 1e-3 --atol 1e-3
```

建议至少覆盖以下形状，以验证对齐和尾块逻辑：

```bash
for shape in "8 2048" "1 1" "3 17" "16 1025"; do
  set -- ${shape}
  rm -rf "./data_$1x$2"
  python3 scripts/gen_data.py --shape "$1" "$2" --output-dir "./data_$1x$2"
done
```

每次执行算子后，将对应的 `z.bin` 放到相应目录，再运行 `verify_result.py`。

## 7. 清理

```bash
rm -rf build data data_*
```

`build/`、`data/` 均为运行时生成目录，不属于交付内容。

## 8. 约束与说明

- 只支持二维、连续、`ND` 格式、`float16` 的输入；
- 不支持广播、类型提升、任意轴或非连续 stride；
- 输入 `x`、`y` 的形状必须完全相同，否则 Tiling 阶段返回 `GRAPH_FAILED`；
- 输出不包含 padding，元素个数严格为 `N2 * N1`；
- Kernel 使用 `DataCopyPad` 处理尾部非对齐数据，不会读写输入/输出缓冲区之外的内存；
- 工程不包含 Git 元数据，且没有执行 `git init`。
