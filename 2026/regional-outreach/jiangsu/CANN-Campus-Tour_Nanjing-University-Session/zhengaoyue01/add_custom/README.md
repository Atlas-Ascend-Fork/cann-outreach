# add_custom 算子（Ascend C 自定义算子）

`add_custom` 是一个使用 **Ascend C** 开发的逐元素加法算子：对两个输入张量 `x`、`y`
执行逐元素加法，返回结果张量 `z`。

- 数学公式：**z = x + y**
- 输入 / 输出：`x`、`y`、`z` 均为张量，且共享同一 Shape
- Shape：2 维，如 `[N2, N1]`
- 数据类型：`float16`
- 数据格式：`ND`

## 1. 算子功能

| 项目 | 说明 |
| --- | --- |
| 算子名 | `add_custom` |
| 计算 | 逐元素加法 `z[i, j] = x[i, j] + y[i, j]` |
| 输入 | `x`：`[N2, N1]`，`float16`，`ND`；`y`：`[N2, N1]`，`float16`，`ND` |
| 输出 | `z`：`[N2, N1]`，`float16`，`ND` |
| 约束 | `x`、`y` 同 Shape；仅支持 2 维；`N2`、`N1` 均非 0 |

### 实现思路（tiling）

- **Host 侧**（`op_host`）：按 `N2`（行）方向做行并行切分。把 `N2` 行均匀分配到
  可用的 AI Core 上，每个 block 负责 `blockDim[0]` 整行、行宽为整行（`blockDim[1] == N1`）。
  最后一个 block 通过 `inputShape` 对不足 `blockDim[0]` 行的情况做钳制。
- **Kernel 侧**（`op_kernel`）：每个 AI Core 把所属行按 `BUFFER_ELEMS`（4096 个
  `float16`）为粒度从 GM 拷入 UB，调用向量 `Add` 完成 `x + y`，再把结果写回 GM。

## 2. 工程结构

```
add_custom/
├── CMakeLists.txt                  # 构建配置（host 库 + Ascend C kernel）
├── build.sh                        # 构建入口
├── README.md                       # 本文件
├── op_host/                        # Host 侧实现与 tiling
│   ├── inc/
│   │   └── add_custom_tiling.h     # host / kernel 共享的 tiling 结构体
│   └── src/
│       ├── add_custom_tiling.cpp   # Host tiling 实现（TilingAddCustom）
│       └── register_op_def.cc      # GE 算子注册（绑定 tiling 函数）
├── op_kernel/                      # Kernel 侧实现
│   └── add_custom.cpp              # Ascend C kernel（z = x + y）
└── scripts/                        # 辅助脚本与验证脚本
    ├── host_check.py               # 主机侧参考计算（CPU，非 NPU 验证）
    ├── npu_test.py                 # 片上（NPU）验证
    └── run_verify.sh               # 验证入口（串联上述两者）
```

> 约定：测试 / 验证脚本统一放在 `scripts/`，不另建 `test/` 或 `tests/` 目录。

## 3. 适用环境

| 项目 | 说明 |
| --- | --- |
| 硬件 | Ascend NPU（默认目标板 `ascend910b`，可用 `ASCENDC_BOARD` 覆盖） |
| 软件 | CANN（ascend-toolkit）；构建需在 Linux 上进行 |
| 语言 / 标准 | C++17（host）、Ascend C（kernel） |
| 依赖 | CMake ≥ 3.13；`numpy`（仅验证脚本需要） |

环境变量：

```bash
export CANN_ROOT=/usr/local/Ascend/ascend-toolkit/latest   # 或 ASCEND_HOME
```

## 4. 编译命令

构建入口为 `build.sh`（内部调用 CMake）：

```bash
cd add_custom
export CANN_ROOT=/usr/local/Ascend/ascend-toolkit/latest
sh build.sh
```

构建产物（位于 `add_custom/output/`）：

```
output/op_host/libadd_custom_host.so   # Host 侧 tiling + GE 注册
output/op_kernel/add_custom            # Ascend C kernel 目标文件
```

也可手动使用 CMake：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCANN_ROOT="$CANN_ROOT" -DASCENDC_BOARD=ascend910b
cmake --build build -j
```

可覆盖的 CMake / 环境变量：

- `CANN_ROOT` / `ASCEND_HOME`：CANN toolkit 根目录
- `ASCENDC_BOARD`：目标板（默认 `ascend910b`）
- `ASCENDC_COMPILER`：Ascend C（npuarch）kernel 编译器路径
- `ASCENDC_KERNEL_INCLUDE`：`kernel_operator.h` 所在 include 目录

## 5. 验证方法

验证分为**两个相互独立**的环节，请勿将主机侧参考计算当作 NPU 验证：

### 5.1 主机侧参考计算（CPU，非 NPU 验证）

`scripts/host_check.py` 仅在 CPU 上校验算子**数学逻辑**（`z = x + y` 的 float16 舍入行为），
**不在 NPU 上运行**，因此不构成片上验证。

```bash
python3 scripts/host_check.py [N2] [N1]     # 默认 128 x 1024
```

### 5.2 片上（NPU）验证

`scripts/npu_test.py` 是真正的**片上验证**路径：在 Ascend 设备上运行已注册的
`add_custom` 算子，把设备输出与主机参考 `z_ref = x + y` 比对并给出 PASS/FAIL。
它需要 **NPU 设备 + CANN Python 环境**；若未检测到设备，脚本会**直接非 0 退出**，
绝不把无设备的情况判为通过。

```bash
export CANN_ROOT=/usr/local/Ascend/ascend-toolkit/latest
python3 scripts/npu_test.py [N2] [N1]
```

> 说明：`npu_test.py` 中通过 `ge`（图引擎）Python API 构建并运行 `add_custom` 节点的那一段，
> 是随 CANN 版本变化的绑定点，请按你所用 CANN 版本的 `ge` Python 参考补齐；
> 脚本其余部分（设备自检、主机参考、比对、结论）与版本无关。

### 5.3 一键验证

```bash
sh scripts/run_verify.sh          # 先主机侧参考，再做片上 NPU 验证
sh scripts/run_verify.sh host     # 仅主机侧参考计算
sh scripts/run_verify.sh npu      # 仅片上 NPU 验证
```

## 6. 说明与约束

- 本工程仅交付工程文件；**未执行**编译、算子运行或测试。
- `host_check.py` 的输出代表主机侧参考计算结果，**不代表 NPU 验证成功**；
  NPU 验证结论以 `npu_test.py` 在真实设备上的运行结果为准。
- 交付目录不包含 Git 元数据（`.git/`、`.gitignore` 等），不包含缓存、编译产物、
  日志或压缩包；构建产物仅出现在 `output/`（构建时生成，不属于交付内容）。
