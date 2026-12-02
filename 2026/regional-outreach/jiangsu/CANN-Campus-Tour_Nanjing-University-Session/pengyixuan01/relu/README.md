# Relu 算子 (Ascend C)

基于 Ascend C 的逐元素 ReLU 自定义算子：`y = max(x, 0)`。

- **算子名称**: `Relu`（核函数名 `relu`）
- **输入 / 输出**: 1 输入 `x`，1 输出 `y`
- **shape**: 4 维 `[N4, N3, N2, N1]`（host 侧按展平总量 `N4*N3*N2*N1` 分核，与维度划分无关）
- **dtype**: `float16`
- **Format**: `ND`

## 目录结构

```
relu/
├── CMakeLists.txt            # 顶层构建 (指定 CANN 包路径与 SoC 型号)
├── build.sh                  # 编译入口
├── README.md                 # 本说明
├── op_host/                  # host 侧
│   ├── CMakeLists.txt        # 编译原型注册库与 tiling 库
│   ├── relu.cpp              # 算子注册 + tiling 策略
│   └── relu_tiling.h         # host/kernel 共用 tiling 结构
├── op_kernel/                # kernel 侧
│   ├── CMakeLists.txt        # 经 ascendc_library 编译核函数
│   └── relu.cpp              # 核心实现
└── scripts/
    ├── run_test.sh           # 构建 + 测试一键脚本
    └── test_relu.py          # Python 单元测试
```

## 实现要点

1. **向量指令**：核心计算为一条 `Max(yLocal, xLocal, zeroLocal, TILE_LENGTH)`（`y = max(x, 0)`），一次处理整片 128 个 half，无标量循环；全零缓冲用 `LocalSet` 在初始化时一次性填充复用；尾块用 `DataCopyPad` 任意长度搬运，整片按 `TILE_LENGTH` 计算、按实际长度搬出。
2. **批量向量化分核**：tiling 将展平总量均分到 8 个 AIV 核（`BLOCK_DIM=8`），最后一核兜底余量，任意 shape（含不可整除）均正确。
3. **TQue 标准流水线**：`VECIN`（x / 零缓冲）+ `VECOUT`（y）队列，`BUFFER_NUM=2` 双缓冲，GM 搬运与向量计算重叠执行。

关键参数（host 与 kernel 需保持一致）：

| 参数 | 值 | 位置 |
|---|---|---|
| BLOCK_DIM / USE_CORE_NUM | 8 | op_host / op_kernel |
| TILE_LENGTH | 128 | op_kernel |
| BUFFER_NUM | 2 | op_kernel |

## 适用环境

- **昇腾处理器**：Ascend910B 系列（默认 `Ascend910B1`，可通过参数切换为 `Ascend910B3` 等）。
- **CANN**：需安装含 Ascend C 工具链（`ascendc` cmake 模块）与自定义算子依赖库（`exe_graph` / `register` / `tiling_api` / `rt2_registry`）的 CANN 包，建议 CANN 8.x。
- **操作系统**：Linux（CANN 官方编译运行环境；Windows 下请通过 WSL/远程 Linux 编译）。
- **运行依赖**：单元测试仅依赖 `numpy`，无需 NPU。

## 编译

```bash
# 1. 环境（按实际安装路径）
export ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest
source ${ASCEND_CANN_PACKAGE_PATH}/bin/setenv.bash

# 2. 编译（默认 Ascend910B1，可传参指定型号）
cd relu
bash build.sh Ascend910B1

# 或手动:
mkdir -p build_out && cd build_out
cmake .. -DASCEND_CANN_PACKAGE_PATH=${ASCEND_CANN_PACKAGE_PATH} -DSOC_VERSION=Ascend910B1
cmake --build . -j16
```

产物（`build_out/`）：

| 产物 | 说明 |
|---|---|
| `libcust_opsproto_rt2.0.so` | 算子原型注册库（shape/type 推导、算子定义） |
| `libcust_opmaster_rt2.0.so` | tiling 库（8 核分片策略） |
| `librelu_kernels.so` | kernel 侧动态库（含 `aclrtlaunch_relu` 拉起接口） |

## 验证

```bash
# 一键: 构建 + 单元测试
bash scripts/run_test.sh Ascend910B1

# 仅单元测试（tiling 分核逻辑 + ReLU golden 数学校验, 纯 CPU, 无需 NPU）
python3 scripts/test_relu.py
```

`scripts/test_relu.py` 覆盖：

- **tiling 分核策略**：镜像 kernel `Init`/`Process` 逻辑，校验 8 核分片不重叠、无遗漏、连续，尾块正确兜底（可整除 / 不可整除）。
- **逐片循环**：`TILE_LENGTH=128` 分片覆盖每核全部数据，尾片长度正确。
- **ReLU 数学正确性**：`y = max(x, 0)` golden 校验，含逐值语义（负数/零→0，正数保留）、float16 精确可表示数据、二进制落盘/回读一致性与 ND 行主序展平布局。

如需在 NPU 上端到端验证，可将构建产物部署到 `ASCEND_OPP_PATH` 后用 torch_npu / acl 拉起（见下）。

## 部署与调用（NPU）

本工程为简化版（不含 msopgen 生成的 framework/cmake 辅助目录）。如需以自定义算子包方式部署到 `ASCEND_OPP_PATH`，推荐：

```bash
# 用 msopgen 生成完整工程后，将本工程 op_host/op_kernel 实现拷入再编译
${ASCEND_CANN_PACKAGE_PATH}/python/site-packages/bin/msopgen gen -i relu.json \
    -c ai_core-Ascend910B1 -lan cpp -out ReluProject
```

直接调用方式：链接 `librelu_kernels.so`，include 生成的 `aclrtlaunch_relu.h`，调用

```cpp
aclrtlaunch_relu(blockDim, nullptr, stream, x, y, workspace, tiling);
```

其中 `x/y` 为 device 侧 `uint8_t*` 指针，`tiling` 为 op_host tiling 库产出的 tiling 数据（或自填 `totalLength` 的 `TilingData` 结构）。
