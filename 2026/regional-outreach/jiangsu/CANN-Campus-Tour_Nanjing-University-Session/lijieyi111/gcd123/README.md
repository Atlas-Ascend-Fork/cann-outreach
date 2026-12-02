# gcd123 Ascend C 最大公约数算子

## 1. 算子功能

`gcd123` 是一个基于 Ascend C 开发的自定义算子，用于逐元素计算两个张量的最大公约数（Greatest Common Divisor，GCD）。

- 输入：`self`、`other`，均为 2 个 `float16`、`ND` 格式、4 维张量。
- 输出：`out`，1 个 `float16`、`ND` 格式、4 维张量。
- Shape：输入形状均为 `[N4, N3, N2, N1]` 形式；两个输入按维度从右向左满足 Broadcast 关系，输出形状等于二者广播后的形状。
- 计算规则：对有限输入取绝对值并截断为整数，再计算整数最大公约数，最后按 round-to-nearest-even 规则转换回 `float16`。

示例：

```text
self  shape = [2, 1, 3, 1]
other shape = [1, 2, 1, 4]
out   shape = [2, 2, 3, 4]
```

边界规则：

```text
gcd(0, 0) = 0
gcd(0, n) = |n|
gcd(n, 0) = |n|
gcd(-a, b) = gcd(|a|, |b|)
```

推荐输入为 `float16` 可精确表示的有限整数（建议范围 `[-2048, 2048]`，更大整数只要能被 `float16` 精确表示也可使用）。非整数输入按绝对值截断，例如 `1.5` 按 `1`、`2.5` 按 `2` 处理；`Inf/NaN` 按 `0` 处理。这些规则在 Host、Kernel 和 Python 参考实现中保持一致。

> CANN 要求自定义算子的 Operator Type 使用大驼峰命名。本工程的 Operator Type 为 `Gcd123`，工程名、Kernel 入口和 ACLNN 接口名为 `gcd123` / `aclnnGcd123`。

## 2. 适用环境

- 操作系统：Linux x86_64 或 aarch64。
- CANN：已安装 CANN Toolkit，包含 `msopgen`、Ascend C 编译器和算子打包工具；建议 CANN 8.0 及以上版本。
- 硬件：Atlas A2 训练/推理系列（`ascend910b`）、Atlas A3 系列（`ascend910_93`）。默认 SoC 为 `ascend910b`。
- 构建依赖：`bash`、`CMake >= 3.16`、`realpath`、`nproc`（或手工指定 `--jobs`）。
- 离线脚本依赖：Python 3.8 及以上，仅使用标准库，不需要 NumPy、CANN 或 NPU。
- 工程中未包含任何编译产物或测试数据；`build/` 会在编译时生成，不属于交付内容。

CANN 环境变量需要先配置，例如：

```bash
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
```

`scripts/build_operator.sh` 在 `msopgen` 不在 `PATH` 时会尝试常见安装路径下的 `set_env.sh`。也可以通过 `ASCEND_HOME_PATH` 指定 Toolkit 根目录。

## 3. 工程目录

```text
gcd123/
├── op_host/
│   └── gcd123.cpp                # Shape/DType 推导、Tiling、算子原型注册
├── op_kernel/
│   ├── gcd123.cpp                # Ascend C Kernel 入口与 GCD 实现
│   └── gcd123_tiling.h           # Host/Kernel 共享 Tiling 数据结构
├── scripts/
│   ├── build_operator.sh         # 内部构建脚本：msopgen 生成工程、注入源码并打包
│   ├── gcd123.json               # msopgen 算子原型描述
│   ├── check_project.py          # 交付目录结构和关键内容检查
│   ├── gcd123_reference.py       # float16 与 Broadcast GCD 参考实现
│   ├── selftest_reference.py     # 参考实现自测
│   ├── gen_testdata.py           # 生成二进制测试输入/期望输出
│   ├── verify_result.py          # 逐 bit 比对实际输出与期望输出
│   └── run_validation.sh         # 一键离线验证入口
├── build.sh                      # 对外构建入口
├── CMakeLists.txt                # 顶层构建配置
└── README.md
```

## 4. 实现说明

### 4.1 Host 侧

`op_host/gcd123.cpp` 完成以下工作：

1. `InferShape`：检查两个输入都是 rank-4、各维为正，逐维推导 Broadcast 形状并写入输出。
2. `InferDataType`：强制输入、输出均为 `float16`。
3. `TilingFunc`：
   - 校验输入/输出 dtype、rank、形状及 Broadcast 合法性；
   - 计算每个输入相对于输出 4 维坐标的 stride，被广播的维度 stride 置 0；
   - 计算输出元素总数，生成 `Gcd123TilingData`；
   - 根据 AIV 核数和输出规模设置 `blockDim`，按输出连续区间切分给各核；
   - 设置 workspace 大小为 0，算子不需要额外 Global Memory 缓冲。
4. `OpDef` 注册输入 `self`、`other` 和输出 `out`，关联 Shape/DType 推导与 Tiling 函数。

### 4.2 Kernel 侧

`op_kernel/gcd123.cpp` 使用标量 Gather 方式实现通用的四维 Broadcast，核心步骤如下：

1. 每个 AI Vector 核取得输出连续区间 `[begin, end)`。
2. 将 `begin` 还原为 4 维坐标，并根据 Host 传入的 stride 得到两个输入的起始偏移。
3. 逐元素读取两个 `float16` 的原始 bit，按指数/尾数提取绝对值整数部分。
4. 使用欧几里得算法计算无符号整数 GCD。
5. 将结果按 round-to-nearest-even 编码为 `float16` bit 并写回连续输出。
6. 用进位式坐标游标推进到下一个输出元素，元素循环内不做整除，避免重复坐标计算。

该实现不申请 workspace，也不需要物化广播后的输入缓冲，因此可覆盖四维中任意维度的 Broadcast。由于 GCD 不是 Ascend C 提供的单条向量指令，本工程优先保证广播语义和边界行为正确，没有额外引入近似计算。

### 4.3 构建方式

顶层 `CMakeLists.txt` 是稳定的构建入口，`build.sh` 调用 CMake，再由 `scripts/build_operator.sh` 使用当前 CANN 版本自带的 `msopgen` 生成匹配版本的工程骨架，把本工程的 `op_host/`、`op_kernel/` 注入生成目录并执行官方构建流程。这样可以避免把某个 CANN 版本的 `cmake/` 辅助脚本固化进交付目录，同时保证根目录只包含要求的六项。

生成工程、构建日志和 `.run` 包均位于 `build/` 下，不会写回源码目录。

## 5. 编译方法

在工程根目录执行：

```bash
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh

# Atlas A2，默认 SoC 也是 ascend910b
bash build.sh --soc ascend910b --jobs 8

# Atlas A3 使用：
# bash build.sh --soc ascend910_93 --jobs 8

# 清理后重新编译：
# bash build.sh --soc ascend910b --clean
```

成功后会输出算子包路径，默认位于：

```text
build/operator_workspace/package/custom_opp_<os>_<arch>.run
```

安装算子包：

```bash
cd build/operator_workspace/package
./custom_opp_*.run
```

也可以直接使用 CMake：

```bash
cmake -S . -B build -DSOC_VERSION=ascend910b -DGCD123_JOBS=8
cmake --build build --target package --parallel 8
```

`build.sh` 支持的参数：

| 参数 | 说明 |
| --- | --- |
| `--soc <soc>` | 目标 SoC，默认 `ascend910b` |
| `--jobs <n>` | 并行编译任务数，默认 `nproc` |
| `--build-dir <dir>` | 构建目录，默认 `build/`，必须位于工程目录内 |
| `--clean` | 构建前删除构建目录 |
| `-h, --help` | 显示帮助 |

## 6. 验证方法

### 6.1 离线结构与参考模型验证（无需 CANN/NPU）

```bash
bash scripts/run_validation.sh
```

该脚本依次执行：

1. `check_project.py`：检查根目录严格只有六项、无 Git 元数据/缓存/编译产物/压缩包/日志，检查关键注册与文件内容。
2. `selftest_reference.py`：验证 float16 bit 转换、Broadcast 推导、零值/负值/大值、截断规则等 7 组自测。
3. `gen_testdata.py` + `verify_result.py`：生成 6 组 `float16` 二进制用例，并用参考输出闭环检查生成器和比较器。

成功输出类似：

```text
PASS: gcd123 project audit (14 files; exactly six root entries)
PASS: gcd123 reference self-test (7 groups)
PASS: all offline checks completed
```

### 6.2 生成 NPU 测试数据

```bash
python3 scripts/gen_testdata.py --out /tmp/gcd123_cases
```

输出包括：

```text
/tmp/gcd123_cases/
├── cases.json
├── case_000_self.bin
├── case_000_other.bin
├── case_000_expected.bin
├── case_000_out.bin       # 全零占位，供调用程序写入/覆盖
└── ...
```

`cases.json` 给出每组用例的 `self`/`other`/`out` 四维形状、元素个数、输入文件和期望输出文件。二进制格式为 little-endian `float16`，按行优先排列。

### 6.3 NPU 端到端验证

1. 按第 5 节编译并安装自定义算子包。
2. 在调用程序中按 `cases.json` 创建 `self`、`other`、`out` 三个 `aclTensor`（`ACL_FLOAT16`、`ACL_FORMAT_ND`），输入数据来自 `case_NNN_self.bin` / `case_NNN_other.bin`。
3. 调用生成的 ACLNN 接口：

   ```cpp
   aclnnGcd123GetWorkspaceSize(self, other, out, &workspaceSize, &executor);
   aclnnGcd123(workspace, workspaceSize, executor, stream);
   ```

4. 将每个输出写为 `case_NNN_out.bin`，统一放在结果目录中。
5. 逐 bit 比较：

   ```bash
   python3 scripts/verify_result.py \
       --case-dir /tmp/gcd123_cases \
       --actual-dir /path/to/results \
       --verbose
   ```

全部通过时返回 0：

```text
PASS case_000/broadcast_4d: 48 elements
...
RESULT: 6 passed, 0 failed
```

也可以只比较单个文件：

```bash
python3 scripts/verify_result.py --expected expected.bin --actual out.bin
```

### 6.4 已执行的验证范围

本次交付按要求未执行 Ascend C 编译、算子运行或 NPU 测试；工程中提供的是可复现的离线检查脚本和 NPU 端到端验证步骤。实际部署前建议在目标 CANN 版本和 SoC 上完成第 6.3 节验证。

## 7. 约束与已知边界

- 仅支持 rank 恰好为 4 的静态正形状；不支持标量、rank 0-3/5-8 或动态维。
- 仅支持 `float16` 输入/输出和 `ND` 格式，不支持 dtype 混合或属性参数。
- 两个输入必须满足逐维 Broadcast 规则：维度相等，或其中一个为 1。
- 输出必须是两个输入广播后的完整形状。
- 输入为非整数时按绝对值截断；`Inf/NaN` 按 0 处理，不属于推荐输入域。
- Kernel 为通用标量 Gather 实现，未做多向量指令优化；如用于大 Shape 性能场景，可在此基础上增加连续输入的批量 DMA/向量快路径。
