# add_custom Ascend C 算子工程

## 算子功能

`add_custom` 使用 Ascend C 实现两个二维 `float16` 张量的逐元素加法，数学表达式为：

```text
z = x + y
```

输入输出规格如下：

| 名称 | 角色 | Shape | 数据类型 | 数据格式 | 说明 |
| --- | --- | --- | --- | --- | --- |
| `x` | 输入 | `[N2, N1]` | `float16` | ND | 第一个加数 |
| `y` | 输入 | `[N2, N1]` | `float16` | ND | 第二个加数，形状必须与 `x` 相同 |
| `z` | 输出 | `[N2, N1]` | `float16` | ND | 逐元素和 |

- 不支持广播；`x`、`y` 的形状必须完全一致。
- 两个维度在运行时展平为一维处理，因此 `N1` 可以不是 32 字节对齐长度，Kernel 会正确处理尾块。
- 支持 `N2 * N1 = 0` 的空张量（Tiling 将块数设为 1，Kernel 直接返回）。
- 张量元素总数不超过 `UINT32_MAX`；更大的张量需要扩展为 64 位索引方案。

## 目录结构

工程根目录严格只包含以下六项：

```text
add_custom/
├── op_host/
│   ├── add_custom.cpp          # Host 侧原型、Shape/DataType 推导、Tiling
│   └── add_custom_tiling.h     # Host/Kernel 共用的 TilingData 定义
├── op_kernel/
│   └── add_custom.cpp          # Ascend C Kernel 实现与核函数入口
├── scripts/
│   ├── test_add_custom.py      # 离线数值参考与 Tiling 不变量测试
│   └── verify_project.py       # 目录结构、禁止项和源码标记检查
├── build.sh                    # 构建入口
├── CMakeLists.txt              # 构建配置
└── README.md                   # 本文件
```

## 实现说明

### Host 侧（`op_host/`）

`TilingFunc` 完成以下工作：

1. 校验输入为二维、具体 shape、`x`/`y` 形状一致、数据类型为 `ge::DT_FLOAT16`。
2. 将二维 shape 展平为 `totalLength`，并按 AIV 核数切分；小于 2048 个元素的张量只使用少量核，避免小 shape 启动开销。
3. 为每个核计算连续且互不重叠的 `blockLength`；最后一个核可能略短。
4. 根据 UB 容量、三组队列（`x`、`y`、`z`）和双缓冲计算最大 tile，并将 `tileLength` 对齐到 32 字节（16 个 `half` 元素）。
5. 将 `totalLength`、`blockLength`、`tileLength`、`tileNum` 写入 `AddCustomTilingData`。

TilingData 字段：

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `totalLength` | `uint32_t` | 展平后的元素总数 |
| `blockLength` | `uint32_t` | 每个 AI Core 负责的最大元素数 |
| `tileLength` | `uint32_t` | 每个 UB tile 的元素数，按 32 字节对齐 |
| `tileNum` | `uint32_t` | 单个 AI Core 上的最大 tile 数 |

同时实现 `InferShape`（输出形状等于输入形状）和 `InferDataType`（输出固定为 `float16`）。算子原型通过 `OP_ADD(AddCustom)` 注册，输入输出格式均为 `FORMAT_ND`。

### Kernel 侧（`op_kernel/`）

核函数签名为：

```cpp
extern "C" __global__ __aicore__ void add_custom(
    GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
```

执行流程：

1. 通过 `GET_TILING_DATA` 读取 Host 写入的 TilingData。
2. 每个核根据 `GetBlockIdx()` 定位自己的连续 GM 区间，最后一个核裁剪越界长度。
3. 使用 `TQue` + 双缓冲管理 `VECIN`/`VECOUT`。
4. 使用 `DataCopyPad` 搬入、搬出非 32 字节对齐的尾块，`Add` 对实际元素数做逐元素加法。
5. 每个 tile 独立完成 `CopyIn -> Compute -> CopyOut`，各核之间没有数据依赖。
6. 该算子不需要 workspace，Host 将 workspace 大小设置为 0。

## 适用环境

- 昇腾 AI 处理器：Ascend 910B / Ascend 910_93（AI Core 向量核）。
- CANN Toolkit：8.2.RC1 及以上，需包含 Ascend C 及 `ascendc_kernel_cmake/ascendc.cmake`。
- 操作系统：Linux（x86_64 或 aarch64）。
- 构建工具：CMake 3.16+、GNU Make/Ninja、Bash。
- 辅助脚本：Python 3.8+，仅使用标准库。

Host 侧默认使用 `_GLIBCXX_USE_CXX11_ABI=0`，与 CANN 自带 Host 库的默认 ABI 保持一致；如果目标环境统一使用 ABI=1，请同步修改 `CMakeLists.txt` 中的该编译定义。

如果目标机器不是 `Ascend910B1`，请通过 `--soc` 指定实际型号。型号可从 `npu-smi info` 的 `Chip Name` 获取，并在前面加 `Ascend`，例如 `Chip Name` 为 `910B3` 时使用 `Ascend910B3`。

## 编译

先加载 CANN 环境变量，再执行构建脚本：

```bash
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
source "${ASCEND_HOME_PATH}/bin/setenv.bash"

cd /path/to/add_custom
bash build.sh --soc Ascend910B1
```

`build.sh` 会检查 CANN 路径、`ascendc.cmake` 和 CMake，然后执行：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
      -DASCEND_HOME_PATH="${ASCEND_HOME_PATH}" \
      -DSOC_VERSION=Ascend910B1
cmake --build build --parallel "$(nproc)"
```

未指定 `--soc` 时，脚本会先尝试从 `npu-smi info` 推导型号，否则使用 `Ascend910B1`。可用 `SOC_VERSION` 环境变量或 `--soc` 覆盖。

构建产物位于 `build/out/`：

- `libadd_custom_host.so`：Host 侧算子原型、Shape/DataType 推导和 Tiling 实现。
- `libadd_custom_kernel.a`：Kernel 侧 Ascend C 静态库。

清理生成目录：

```bash
bash build.sh --clean
```

`build/` 是本地生成目录，不属于交付内容。交付前应清理，确保目录中只有上述六个根条目。

## 验证

### 1. 结构与源码静态检查

```bash
cd /path/to/add_custom
python3 scripts/verify_project.py --strict
```

检查内容包括：

- 根目录是否严格为 `op_host/`、`op_kernel/`、`scripts/`、`build.sh`、`CMakeLists.txt`、`README.md` 六项；
- 必需文件是否齐全；
- 是否存在 `.git/`、`.gitignore`、`.gitattributes`、`.gitmodules`、`.gitkeep`、缓存、编译产物、日志、压缩包等禁止内容；
- Shell 脚本是否为 LF 换行；
- Host、Kernel、Tiling、CMake 和 README 是否包含预期的关键实现标记；
- Python 脚本语法是否有效。

执行过本地构建后，如需保留 `build/` 再检查，可去掉 `--strict`；此时脚本会忽略并在输出中提示 `build/`。

### 2. 离线数值与 Tiling 测试

```bash
python3 scripts/test_add_custom.py
```

该脚本不依赖 NPU 或第三方库，覆盖：

- `[1,1]`、`[2,3]`、`[17,31]`、`[64,128]`、空张量等 shape 的 `float16` 逐元素加法参考计算；
- 大量展平长度下的 Tiling 不变量：分核覆盖完整、尾块不越界、tile 按 32 字节对齐、双缓冲 UB 预算不超限；
- Host Tiling 常量与测试模型的一致性。

### 3. 上板验证建议

本工程交付时未执行编译和上板测试。完成构建并将 Host/Kernel 集成到目标 CANN 自定义算子运行框架后，建议至少使用以下 shape 做上板比对：

```text
[1, 1]  [2, 3]  [17, 31]  [64, 128]  [65, 127]
```

期望输出为 `z = x + y`。对于 `float16`，可使用 `atol=1e-3`、`rtol=1e-3` 作为初步容差，并额外检查全零、负数、接近 `float16` 上限的值以及非 32 字节对齐的尾块。

## 交付约束

- 工程内不包含 `.git/`、`.gitignore`、`.gitattributes`、`.gitmodules`、`.gitkeep` 等 Git 文件或元数据。
- 工程内不包含 `build/`、`build_out/`、`*.o`、`*.a`、`*.so`、`*.run`、日志、缓存或压缩包。
- 未执行 `git init`，也未在交付目录中初始化任何版本库。
- 所有测试/验证脚本统一放在 `scripts/`，没有 `test/` 或 `tests/` 目录。
