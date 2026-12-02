# AddCustom 自定义算子工程

## 1. 算子功能

**算子名称**：`add_custom`（算子类型：`AddCustom`）

**数学公式**：

```
z = x + y
```

对两个输入张量 `x`、`y` 执行**逐元素加法（element-wise add）**，返回结果张量 `z`。

| 项目 | 说明 |
| --- | --- |
| 输入 | `x`、`y`，两个必选输入张量 |
| 输出 | `z`，一个必选输出张量，shape 与输入完全相同 |
| 数据类型 | `float16`（fp16），x / y / z 一致 |
| 数据格式 | `ND` |
| Shape 形状 | 2 维，如 `[N2, N1]`；逐元素算子按展平后的总元素数 `N2 * N1` 切分计算 |
| Workspace | 不需要（workspace 大小为 0） |
| 并行方式 | 数据并行：总量均分到 `BLOCK_DIM`（8）个 AI Core，每核内再按 `TILE_NUM`（8）块切分，Kernel 侧采用双缓冲三级流水（搬入 → 计算 → 搬出） |

> 注：Kernel 按 `tileNum * BUFFER_NUM` 个等分块处理，为保证不遗漏末尾元素，
> 要求总元素数 `N2 * N1` 可被 `BLOCK_DIM * TILE_NUM * BUFFER_NUM`（8 × 8 × 2 = 128）
> 整除；测试用例所用 shape（[8, 2048]、[16, 512]）均满足该约束。

## 2. 工程结构

```
add_custom/
├── build.sh                 # 编译入口脚本
├── CMakeLists.txt           # 顶层 CMake 构建配置
├── README.md                # 本说明文档
├── op_host/                 # Host 侧实现
│   ├── CMakeLists.txt       # Host 侧 CMake 配置（Tiling / 原型 / aclnn 库）
│   ├── add_custom.cpp       # 算子原型注册、Shape/数据类型推导、Tiling 实现
│   └── add_custom_tiling.h  # Tiling 数据结构定义（Host / Kernel 共享）
├── op_kernel/               # Kernel 侧实现
│   ├── CMakeLists.txt       # Kernel 侧 CMake 配置
│   └── add_custom.cpp       # Ascend C 核函数实现（双缓冲三级流水逐元素加法）
└── scripts/                 # 辅助 / 测试 / 验证脚本
    ├── add_custom_case.json # msopst ST 测试用例定义（[8,2048] 与 [16,512] 两组）
    ├── run_st_test.sh       # 执行 msopst ST 测试的脚本
    └── test_add_custom.py   # Python 功能验证脚本（CPU 参考验证 + 可选 NPU 实测）
```

## 3. 适用环境

| 项目 | 要求 |
| --- | --- |
| 操作系统 | 与 CANN 软件包匹配的 Linux（如 Ubuntu 18.04 / 20.04 / 22.04，x86_64） |
| CANN 软件包 | CANN 8.x 商用版（需包含 `compiler/tikcpp/ascendc_kernel_cmake` 中的 `npu_op_*` 构建接口） |
| 昇腾 AI 处理器 | 默认按 `Ascend910B` 配置；其他型号请同时修改下方三处并保持一致：<br>① `op_host/add_custom.cpp` 中 `AICore().AddConfig("...")`<br>② 根目录 `CMakeLists.txt` 中 `ASCEND_SOC_SERIES`<br>③ `build.sh` 中 `ASCEND_SOC_SERIES` 环境变量（或命令行传入）<br>实际型号可通过 `npu-smi info` 查询 |
| CMake | 3.16 及以上 |
| 测试工具（验证用） | CANN 自带 `msopst`（ST 测试）；可选 `torch + torch_npu`（NPU 实测） |

## 4. 编译命令

在算子工程根目录（`add_custom/`）下执行：

```bash
# 1. 加载 CANN 环境变量（路径按实际安装位置调整）
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh

# 2. 编译并打包（build.sh 内部自动完成 CMake 配置 + 编译 + 打包）
./build.sh

# 仅编译 kernel 二进制（调试用，可选）
./build.sh binary
```

可通过环境变量覆盖默认配置：

```bash
ASCEND_HOME=/path/to/ascend-toolkit/latest \
ASCEND_SOC_SERIES=Ascend910B \
./build.sh
```

编译成功后，在 `build_out/` 目录下生成自定义算子安装包 `custom_opp_<os>_<arch>.run`
（例如 `custom_opp_ubuntu_x86_64.run`）。

### 部署算子包

```bash
cd build_out
./custom_opp_ubuntu_x86_64.run                    # 部署到默认算子库目录
# 或指定安装目录：
./custom_opp_ubuntu_x86_64.run --install-path=/path/to/opp
```

部署后算子位于 `opp/vendors/customize/` 目录；如指定了 `--install-path`，
使用前需执行：

```bash
source /path/to/opp/vendors/customize/bin/set_env.bash
```

## 5. 验证方法

测试脚本统一位于 `scripts/` 目录，提供三种验证方式：

### 方式一：CPU 参考验证（无需硬件，随时可跑）

```bash
python3 scripts/test_add_custom.py
# 自定义 shape / 随机种子：
python3 scripts/test_add_custom.py --shape 16 512 --seed 42
```

脚本会：生成随机 fp16 输入 → 用 NumPy 计算参考输出 `z = x + y` → 校验
2 维 shape / fp16 类型 / ND 格式约束 → 校验 Tiling 整除约束，并打印参考结果。

### 方式二：NPU 实测验证（需已部署算子包 + 昇腾硬件 + torch_npu）

```bash
python3 scripts/test_add_custom.py --npu
```

将输入上板执行 `AddCustom` 算子，并与 CPU 参考结果按 fp16 精度容差（1e-2）比对。
环境不满足时自动跳过并给出说明。

### 方式三：msopst ST 测试（CANN 官方 ST 测试工具，需已部署算子包 + 昇腾硬件）

```bash
bash scripts/run_st_test.sh -s Ascend910B   # -s 指定 AI 处理器型号（npu-smi info 查询）
```

脚本基于 `scripts/add_custom_case.json` 中的两组用例（`[8, 2048]` 与 `[16, 512]`，
fp16 / ND）自动完成"生成测试用例 → 上板执行 → 与 CPU 参考比对"，执行完成后
查看 `build_out/st_test/` 下的 `st_report.json` 获取详细结果。全部用例通过时
`failed count: 0`。

## 6. 关键实现说明

- **Host 侧**（`op_host/add_custom.cpp`）：
  - `ops::AddCustom` 继承 `OpDef` 完成算子原型注册（输入输出均为 fp16 / ND），
    并通过 `OP_ADD(AddCustom)` 注册；
  - `ge::InferShape` / `ge::InferDataType` 实现入图场景的 shape 与类型推导
    （输出等于输入）；
  - `optiling::TilingFunc` 计算 Tiling 参数：`totalLength`（总元素数）与
    `tileNum`（每核分块数），序列化后经 `TilingKey=1` 传递给 Kernel 侧。
- **Tiling 结构**（`op_host/add_custom_tiling.h`）：`TilingData` 含
  `totalLength`、`tileNum` 两个字段，Host / Kernel 共享。
- **Kernel 侧**（`op_kernel/add_custom.cpp`）：`KernelAdd` 类实现
  VECIN / VECOUT 双缓冲（`BUFFER_NUM=2`）三级流水——`CopyIn`（GM→L1 搬入）、
  `Compute`（调用 `AscendC::Add` 计算 `z = x + y`）、`CopyOut`（L1→GM 搬出），
  搬入、计算、搬出在队列机制下重叠执行。

## 7. 常见问题

| 问题 | 处理方法 |
| --- | --- |
| 编译时 `find_package(ASC)` 失败 | 检查 `ASCEND_HOME` / `ASCEND_CANN_PACKAGE_PATH` 是否指向正确的 CANN 安装目录 |
| `AddConfig` 型号与实际硬件不符 | 修改 `op_host/add_custom.cpp` 中的型号，与 CMake / build.sh 中的 `ASCEND_SOC_SERIES` 保持一致后重新编译 |
| 结果末尾若干元素不正确 | 检查 shape 是否满足整除约束（见第 1 节"注"），或调整 `BLOCK_DIM` / `TILE_NUM` |
| 部署后框架找不到算子 | 确认已执行 `source .../vendors/customize/bin/set_env.bash`（指定 `--install-path` 部署时） |
