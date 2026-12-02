# add_custom

基于 **Ascend C** 的逐元素加法自定义算子工程。输入张量 `x`、`y` 与输出张量 `z` 具有相同的二维 Shape 和数据类型，计算式为：

```text
z = x + y
```

本工程采用 **Kernel Launch 直调**方式组织：Host 侧完成参数校验、Tiling 计算和 ACL 资源管理，Kernel 侧用 Ascend C 向量指令 `Add` 完成计算，可直接构建出可执行程序并在 NPU 上验证数值结果。

## 1. 算子规格

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom` |
| Kernel 入口 | `add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)` |
| 数学公式 | `z = x + y` |
| 输入 `x` | 2 维张量 `[N2, N1]`，`float16`，ND |
| 输入 `y` | 2 维张量 `[N2, N1]`，`float16`，ND |
| 输出 `z` | 2 维张量 `[N2, N1]`，`float16`，ND |
| Shape 约束 | `x` 与 `y` 形状完全一致；`N2 > 0`、`N1 > 0`；`N2 * N1 <= UINT32_MAX` |
| 布局假设 | ND 连续内存，`z` 与 `x`、`y` 不重叠 |
| 支持 SoC | Ascend 910B / 910_93 / 310P / 310B 等，使用 `SOC_VERSION` 指定 |

例如 `[8, 2048]` 表示 `N2 = 8`、`N1 = 2048`，共 16384 个 `float16` 元素。

## 2. 工程结构

```text
add_custom/
├── op_host/
│   ├── add_custom.cpp          # Host 侧：Tiling 计算、ACL 资源管理、Kernel 下发、结果落盘
│   └── add_custom_tiling.h     # Host / Kernel 共享的 POD Tiling 结构
├── op_kernel/
│   └── add_custom.cpp          # Kernel 侧：多核切分 + 核内分块 + 双缓冲流水 + 尾块处理
├── scripts/
│   ├── gen_data.py             # 生成 float16 输入和 golden 输出
│   ├── verify_result.py        # 输出与 golden 的逐元素精度校验
│   └── run_test.sh             # 一键构建、造数、运行、校验
├── build.sh                    # 构建入口
├── CMakeLists.txt              # CMake 构建配置
└── README.md
```

工程交付时根目录仅包含上述六项；`build/` 与 `data/` 都是构建或运行阶段生成的临时目录，不属于源码交付内容。

## 3. 实现说明

### 3.1 Host 侧

`op_host/add_custom.cpp` 完成：

1. 解析命令行参数 `[N2] [N1] [blockDim]`，默认 `8 2048 8`；
2. 按元素总数和可用核数计算 Tiling：
   - `blockLength`：每个 AI Core 处理的连续元素数，按 16 个 `float16`（32 Byte）向上对齐；
   - `tileLength`：核内分块大小，按 32 Byte 对齐并限制在合理范围；
   - `blockNum`：实际下发的 AI Core 数；数据量小时自动减少核数；
3. 读取 `data/input_x.bin`、`data/input_y.bin`；
4. 用 `aclrtMalloc` 分配 Device 内存，将 Tiling 结构和输入数据拷贝到 Device；
5. 通过 `ACLRT_LAUNCH_KERNEL(add_custom)` 下发 Kernel；
6. 将结果写回 `data/output_z.bin`。

Tiling 结构定义在 `op_host/add_custom_tiling.h`，只有 `uint32_t` 字段，Host 与 Kernel 的布局严格一致，通过 Device GM 按字节传递。

### 3.2 Kernel 侧

`op_kernel/add_custom.cpp` 将 `[N2, N1]` 视为连续一维数据：

- **多核切分**：第 `i` 个 AI Core 处理 `[i * blockLength, (i + 1) * blockLength)` 范围，最后一个核只处理剩余元素；
- **核内分块**：每个核按 `tileLength` 循环，`TPipe` + `TQue` 使用 2 份 buffer 形成双缓冲流水；
- **计算**：使用 Ascend C 向量接口 `Add(zLocal, xLocal, yLocal, count)`；
- **尾块**：输入/输出长度不是 32 Byte 整数倍时，使用 `DataCopyPad` 搬运，避免越界；向量计算按 32 Byte 对齐长度执行，但只写回有效元素；
- **空核保护**：`blockIdx >= blockNum` 或分不到数据的核直接返回。

## 4. 适用环境

- Linux（x86_64 或 aarch64）开发机，已连接 Ascend NPU；
- CANN Toolkit（建议 CANN 8.x，包含 Ascend C 编译器、`ascendc.cmake` 和 AscendCL）；
- CMake >= 3.16；
- Python 3.8+，`numpy`（造数与精度校验）；
- 与目标设备匹配的驱动和固件；无需 PyTorch。

在 Windows 上可以阅读和修改源码，但 Ascend C Kernel 的编译和运行需要在 Linux + CANN 环境完成。

配置环境变量（路径按实际安装位置调整）：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_CANN_PACKAGE_PATH="${ASCEND_HOME_PATH}"
python3 -m pip install numpy    # 若尚未安装
```

## 5. 编译命令

在工程根目录执行：

```bash
cd /path/to/add_custom
bash build.sh
```

`build.sh` 会调用 CMake 完成 Kernel 库和 Host 可执行程序的构建。默认目标 SoC 为 `Ascend910B1`；若设备不同，通过参数或环境变量覆盖：

```bash
# 方式一：命令行指定
bash build.sh --soc Ascend910B3

# 方式二：环境变量指定
SOC_VERSION=Ascend310P3 bash build.sh
```

也可以直接使用 CMake：

```bash
cmake -S . -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DSOC_VERSION=Ascend910B1 \
    -DASCEND_CANN_PACKAGE_PATH="${ASCEND_HOME_PATH}"
cmake --build build --parallel "$(nproc)"
```

构建产物：

| 产物 | 说明 |
| --- | --- |
| `build/add_custom` | Host 可执行程序 |
| `build/libadd_custom_kernel.so` | Ascend C Kernel 库（由 `ascendc_library` 生成） |
| `build/aclrtlaunch_add_custom.h` | 自动生成的 Kernel 启动头文件 |

> 不同 CANN 版本下 `ascendc_library` 的库类型可能不同。若链接阶段出现 `aclrtlaunch_add_custom` 未定义符号，可执行
> `cmake -S . -B build -DADD_CUSTOM_KERNEL_LIB_TYPE=STATIC ...` 后重新构建。

## 6. 验证方法

### 6.1 一键验证

```bash
bash scripts/run_test.sh 8 2048 8
```

参数依次为 `N2`、`N1`、`blockDim`，可省略，默认 `8 2048 8`。该脚本依次完成：

1. 调用 `build.sh` 构建工程；
2. 用 `gen_data.py` 生成 `float16` 输入与 golden；
3. 运行 `build/add_custom`；
4. 用 `verify_result.py` 校验 `z = x + y`。

全部通过时最后会输出类似：

```text
[INFO] shape=(8, 2048), dtype=float16, format=ND, elements=16384
[INFO] max_abs_error=0.000000e+00, max_rel_error=0.000000e+00
[PASS] add_custom verification passed: 16384/16384 elements within tolerance
[INFO] add_custom test finished successfully
```

### 6.2 分步验证

```bash
# 1. 构建
bash build.sh

# 2. 生成 [N2, N1] = [8, 2048] 的 float16 输入和 golden
python3 scripts/gen_data.py --n2 8 --n1 2048

# 3. 在 NPU 上运行，结果写入 data/output_z.bin
./build/add_custom 8 2048 8

# 4. 独立精度校验
python3 scripts/verify_result.py
```

`run_test.sh` 和 Host 程序默认在工程根目录下读写 `data/`。若需指定其他目录，可设置环境变量：

```bash
ADD_CUSTOM_DATA_DIR=/tmp/add_custom_data ./build/add_custom 8 2048 8
```

### 6.3 边界 Shape 验证

尾块和非对齐路径可用任意正数 Shape 验证，例如：

```bash
bash scripts/run_test.sh 3 100 2
bash scripts/run_test.sh 17 35 4
```

总元素数不是 16 的倍数时，Kernel 会使用 `DataCopyPad` 处理尾部。

精度判定标准为 `|actual - golden| <= atol + rtol * |golden|`，默认 `atol=2e-3`、`rtol=1e-3`。可通过
`python3 scripts/verify_result.py --atol 1e-3 --rtol 1e-3` 调整。

### 6.4 清理临时文件

验证会生成 `build/` 和 `data/`。如需将目录恢复为纯源码交付状态：

```bash
rm -rf build data
```

## 7. 参数与注意事项

- `N2`、`N1` 必须为正整数，且 `x`、`y` 形状必须一致；Host 侧会检查输入文件大小是否与给定 Shape 匹配。
- `blockDim` 默认 8，建议不超过设备的 AI Core 数量；数据量小时 Host 会自动减少实际核数。
- 默认 SoC 为 `Ascend910B1`，在其他设备上编译时必须使用与实际设备匹配的 `SOC_VERSION`。
- Tiling 字段使用 `uint32_t`，因此 `N2 * N1` 不能超过 `4294967295`；大 Shape 可改用 `uint64_t` 扩展。
- 本工程使用 Kernel Launch 直调，不包含 ACLNN 安装包、GE 图插件或 `msopgen` 生成的框架目录；如需接入 ACLNN，可将本工程的 Tiling 与 Kernel 接入标准自定义算子工程。
- 构建和运行过程中不会创建 `.git/`、缓存、日志或压缩包；提交前按 6.4 节清理 `build/`、`data/` 即可。
