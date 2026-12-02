# add_custom 算子工程（Ascend C）

基于 **Ascend C** 编程语言实现的自定义算子工程，算子名称 `add_custom`（算子原型注册名 `AddCustom`），对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`：

```text
z = x + y
```

## 1. 算子功能

| 项目 | 说明 |
| ---- | ---- |
| 算子名称 | `add_custom`（算子原型注册名 `AddCustom`，Kernel 入口函数 `add_custom`） |
| 功能 | 对输入张量 `x`、`y` 逐元素相加，输出 `z = x + y` |
| 输入 | `x`：float16，ND 格式；`y`：float16，ND 格式（与 `x` 同 shape） |
| 输出 | `z`：float16，ND 格式，shape 与 `x` 一致 |
| Shape | 2 维，如 `[N2, N1]` |
| 数据类型 | float16（半精度） |
| 数据排布 | ND |
| Tiling 参数 | `totalLength`（元素总数）、`tileLength`（单次迭代处理元素个数），由 Host 侧自动计算下发 |

### 约束说明

- `x`、`y` 的 shape 与数据类型必须一致；
- 输入张量元素总数（`N2 * N1`）需为 **16 的倍数**（float16 按 32 字节对齐，16 个元素 = 32 字节），这是 Ascend C 矢量算子 `DataCopy` / `Add` 接口对搬运与计算粒度的常规对齐约束；若需支持任意长度，可在 Kernel 尾块处理中扩展 `DataCopyPad` 等接口；
- 默认面向 **Ascend 910B** 系列芯片（`SOC_VERSION=ascend910b`），其他芯片请在编译时修改 `SOC_VERSION`。

## 2. 工程结构

```text
add_custom/
├── op_host/                        # Host 侧实现与 tiling 文件
│   ├── add_custom.cpp              # Tiling 策略实现（核数划分、tileLength 计算、tiling 下发）
│   ├── add_custom_proto.cpp        # 算子原型注册（输入/输出定义、Shape 推导）
│   └── add_custom_tiling.h         # Tiling 数据结构定义（Host/Kernel 共用）
├── op_kernel/                      # Kernel 侧实现
│   └── add_custom.cpp              # Ascend C 核函数（CopyIn→Compute→CopyOut 三级流水），
│                                   # 内含 CPU 调试模式 main（由 ASCENDC_CPU_DEBUG 宏控制）
├── scripts/                        # 辅助脚本与测试/验证脚本
│   ├── gen_data.py                 # 生成 float16 输入数据与黄金输出（numpy）
│   ├── compare_outputs.py          # 二进制结果比对（最大绝对误差、PASS/FAIL）
│   ├── msit_add_custom.py          # NPU 模式验证：msit 调用算子并与黄金结果比对
│   ├── run_cpu_mode.sh             # CPU 调试模式一键验证（编译→造数→运行→比对）
│   └── run_npu_mode.sh             # NPU 模式一键验证（编译安装→msit 调用→比对）
├── build.sh                        # 构建入口
├── CMakeLists.txt                  # 构建配置
└── README.md                       # 本文档
```

## 3. 适用环境

| 类别 | 要求 |
| ---- | ---- |
| 硬件 | 昇腾 AI 处理器，默认适配 Atlas 800I A2 等 Ascend 910B 系列；CPU 调试模式无需 NPU |
| 软件 | CANN 8.0.RC1 及以上（需包含 Ascend C 开发套件：ccec 编译器、Ascend C 算子编程头文件、自定义算子框架） |
| 操作系统 | Ubuntu 20.04/22.04（x86_64）、openEuler 22.03 / Kylin V10（aarch64）等 CANN 支持版本 |
| 编译器 | Host 侧：g++（支持 C++17）；Kernel 侧：CANN 自带 ccec |
| Python | Python 3.7+，依赖 numpy（造数与比对）；NPU 验证另需 MindStudio Insight（`pip install msit`） |

## 4. 编译命令

### 4.1 环境变量准备

```bash
# 加载 CANN 环境（按实际安装路径调整）
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 自定义算子包安装路径（算子框架从该路径加载自定义算子，建议使用用户可写目录）
export ASCEND_CUSTOM_OPP_PATH=${HOME}/Ascend/opp

# 目标芯片型号（默认 ascend910b，可按需改为 ascend910b1 等具体型号）
export SOC_VERSION=ascend910b
```

### 4.2 NPU 模式（默认）

```bash
bash build.sh
```

构建产物为符合 CANN 规范的自定义算子包，自动安装到：

```text
${ASCEND_CUSTOM_OPP_PATH}/vendors/add_custom/
├── config.ini                       # 算子包加载优先级配置
├── version.info                     # 算子包版本信息
├── framework/libcust_op_master.so   # Host 侧 tiling 实现
├── op_proto/libcust_op_proto.so     # 算子原型注册
└── op_impl/ai_core/tbe/kernel/${SOC_VERSION}/add_custom.o   # Kernel 二进制
```

### 4.3 CPU 调试模式（Ascend C 直调模式，无需 NPU）

```bash
bash build.sh cpu
```

产物为可执行程序 `build_cpu/add_custom_cpu`（以 `-DASCENDC_CPU_DEBUG` 编译 Kernel 源码，在 CPU 上模拟 AI Core 执行）。

### 4.4 清理编译产物

```bash
bash build.sh clean
```

## 5. 验证方法

### 5.1 CPU 调试模式验证（无需 NPU 环境）

一键验证（编译 → 造数 → 运行算子 → 比对）：

```bash
bash scripts/run_cpu_mode.sh 2048,1024
```

也可手动分步执行：

```bash
# 1. 编译 CPU 调试程序
bash build.sh cpu

# 2. 生成测试数据（x.bin、y.bin、z_golden.bin）
python3 scripts/gen_data.py --shape 2048,1024 --output_path scripts/data

# 3. 运行算子并自动比对黄金结果
./build_cpu/add_custom_cpu scripts/data/x.bin scripts/data/y.bin \
    scripts/data/z_actual.bin scripts/data/z_golden.bin

# 4. 独立脚本二次比对
python3 scripts/compare_outputs.py scripts/data/z_actual.bin scripts/data/z_golden.bin
```

预期输出包含 `[PASS] add_custom CPU 调试模式验证通过` 与 `[PASS] 结果比对通过`。

### 5.2 NPU 模式验证（真实昇腾设备）

一键验证：

```bash
bash scripts/run_npu_mode.sh 2048,1024 Ascend910B 0
```

或手动分步执行：

```bash
# 1. 编译并安装算子包（确保运行环境已 export ASCEND_CUSTOM_OPP_PATH）
bash build.sh

# 2. msit 单算子调用：造数 -> NPU 执行 add_custom -> 保存 npu_z.bin -> 与黄金结果比对
python3 scripts/msit_add_custom.py \
    --input_shape 2048,1024 \
    --soc_version Ascend910B \
    --device_id 0 \
    --output_path scripts/data

# 3.（可选）独立脚本比对 NPU 输出与黄金结果
python3 scripts/compare_outputs.py scripts/data/npu_z.bin scripts/data/z_golden.bin
```

预期输出 `[PASS] add_custom NPU 验证通过`。

### 5.3 辅助脚本说明

| 脚本 | 功能 | 关键参数 |
| ---- | ---- | ---- |
| `scripts/gen_data.py` | 随机生成 float16 输入 `x.bin` / `y.bin`，numpy 计算黄金输出 `z_golden.bin` | `--shape`（如 2048,1024）、`--output_path`、`--seed` |
| `scripts/compare_outputs.py` | 比对两个 float16 二进制文件，输出最大绝对误差与 PASS/FAIL | `actual`、`golden`、`--atol`、`--rtol` |
| `scripts/msit_add_custom.py` | NPU 验证：造数 → msit 调用算子 → 保存 `npu_z.bin` → 比对 | `--input_shape`、`--soc_version`、`--device_id`、`--output_path` |
| `scripts/run_cpu_mode.sh` | CPU 调试模式一键验证 | 位置参数：input_shape |
| `scripts/run_npu_mode.sh` | NPU 模式一键验证 | 位置参数：input_shape、soc_version、device_id |

> 注：验证过程生成的数据文件位于 `scripts/data/`，属于运行产物而非工程交付内容，可随时删除。

## 6. 实现与 Tiling 说明

### 6.1 Kernel 侧（op_kernel/add_custom.cpp）

- 采用 Ascend C 三级流水：`CopyIn`（GM→UB，`DataCopy` 搬入 x、y）→ `Compute`（Vector 单元 `Add` 指令）→ `CopyOut`（UB→GM，写回 z）；
- UB 资源由 `TPipe` + `TQue` 管理：x、y、z 共三组队列，每组 **双缓冲**（`BUFFER_NUM = 2`），实现搬运与计算的 overlap；
- 多核切分：各核均分数据（按 32 字节对齐向下取整），除不尽的余量统一交给最后一核处理；
- 尾块处理：最后一次迭代按实际剩余长度搬运与计算；
- Kernel 入口函数签名：`extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)`。

### 6.2 Host 侧 Tiling（op_host/add_custom.cpp）

1. 通过 `platform_ascendc::PlatformAscendC` 获取 AIV 核数与单核 UB 容量；
2. 由输入 `x` 的 shape 计算元素总数 `totalLength = N2 * N1`；
3. 以 32 字节（16 个 float16 元素）为对齐粒度计算核数 `useCoreNum`，保证每核至少分到一个对齐数据块；
4. 依据 UB 容量计算单次迭代长度 `tileLength`：UB 需同时容纳 x、y、z 三组双缓冲，并预留 20% 运行开销；
5. 通过 `AddCustomTilingData` 下发 `totalLength`、`tileLength`，并 `SetBlockDim(useCoreNum)` 设置实际启动核数。

### 6.3 算子原型（op_host/add_custom_proto.cpp）

注册算子类型 `AddCustom`：两个 float16 输入 `x`、`y`，一个 float16 输出 `z`；Shape 推导函数将输出 shape 置为与输入 `x` 一致。

## 7. 常见问题

| 现象 | 处理 |
| ---- | ---- |
| 提示找不到 ccec 编译器 | 确认已 `source set_env.sh` 加载 CANN 环境，且 CANN 版本包含 Ascend C 开发套件 |
| 推理时找不到 AddCustom 算子 | 确认运行环境已 `export ASCEND_CUSTOM_OPP_PATH=<算子包安装路径>`，且 `vendors/add_custom` 目录存在 |
| msit 中找不到算子调用接口 | 确认已安装 msit（`pip install msit`），并参考 MindStudio Insight 自定义算子调试文档核对调用方式 |
| 结果比对失败 | 检查输入是否满足 32 字节对齐约束（元素总数为 16 的倍数），并核对黄金数据生成逻辑 |
| CPU 调试模式编译报找不到 kernel_operator.h | 设置 `ASCEND_TOOLKIT_HOME` 环境变量后重试，或以 `-DASCEND_TOOLKIT_HOME=<路径>` 传给 cmake |
