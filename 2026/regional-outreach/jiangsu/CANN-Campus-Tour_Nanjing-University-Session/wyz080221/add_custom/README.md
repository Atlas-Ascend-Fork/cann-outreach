# add_custom 算子 (Ascend C)

基于 Ascend C 的逐元素加法自定义算子：`z = x + y`

| 项目 | 说明 |
|---|---|
| 算子名 | `AddCustom`（kernel 函数名 `add_custom`） |
| 数学 | `z = x + y`，逐元素 |
| Shape | 2 维 `[N2, N1]`（host 侧按展平总量 `N2*N1` 分核，与维度划分无关） |
| dtype | float16（`DT_FLOAT16`） |
| Format | ND |

## 目录结构

```
add_custom/
├── CMakeLists.txt            # 顶层构建
├── build.sh                  # 编译入口脚本
├── README.md                 # 本说明
├── op_host/                  # host 侧
│   ├── CMakeLists.txt        # 编译原型注册库与 tiling 库
│   ├── add_custom.cpp        # 算子注册 + shape/dtype 推导 + tiling 策略
│   └── add_custom_tiling.h   # host/kernel 共用 tiling 结构
├── op_kernel/                # kernel 侧
│   ├── CMakeLists.txt        # 经 ascendc_library 编译核函数
│   └── add_custom.cpp        # 核心实现
└── scripts/                  # 辅助脚本及测试/验证脚本
    ├── run_test.sh           # 构建 + 测试一键脚本
    └── test_add_custom.py    # Python 单元测试
```

## 适用环境

| 环境项 | 要求 |
|---|---|
| 操作系统 | Linux（CANN 工具包运行平台） |
| CANN | CANN Toolkit 8.x，`ASCEND_CANN_PACKAGE_PATH` 指向工具包路径（默认 `/usr/local/Ascend/ascend-toolkit/latest`） |
| 硬件 | 昇腾 910B 系列（默认 `Ascend910B1`，可用 `Ascend910B3` 等型号） |
| 构建 | CMake >= 3.16，Linux GCC 工具链 |
| 测试 | Python 3 + numpy（CPU 侧单元测试） |

## 编译

```bash
# 1. 环境（按实际安装路径）
export ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest
source ${ASCEND_CANN_PACKAGE_PATH}/bin/setenv.bash

# 2. 编译（默认 Ascend910B1，可传参指定型号）
cd add_custom
bash build.sh Ascend910B1
# 等价于: bash build.sh <SOC_VERSION> <CANN路径>

# 或手动 cmake:
mkdir -p build_out && cd build_out
cmake .. -DASCEND_CANN_PACKAGE_PATH=${ASCEND_CANN_PACKAGE_PATH} -DSOC_VERSION=Ascend910B1
cmake --build . -j16
```

产物（`build_out/`）：

| 产物 | 说明 |
|---|---|
| `libcust_opsproto_rt2.0.so` | 算子原型注册库（OpDef 注册、shape/dtype 推导） |
| `libcust_opmaster_rt2.0.so` | tiling 库 |
| `libadd_custom_kernels.so` | kernel 侧动态库（含 `aclrtlaunch_add_custom` 拉起接口） |

## 验证方法

```bash
# 一键: 构建 + 单元测试
bash scripts/run_test.sh Ascend910B1

# 仅单元测试（CPU 侧，无需 NPU；tiling 分核逻辑 + golden 数学校验）
python3 scripts/test_add_custom.py
# 或 pytest 收集:
pytest scripts/test_add_custom.py -v
```

单元测试覆盖：
1. **tiling 分核策略**：与 `op_host`（`BLOCK_DIM=8`）/`op_kernel`（`TILE_LENGTH=128`）的实现逻辑镜像，校验分片不重叠、无遗漏、尾核兜底余量、任意总量连续覆盖；
2. **数学正确性**：float16 精确可表示的 golden 数据生成与校验（`z = x + y` 无舍入）、二进制落盘/回读一致性、ND 行主序展平布局与 kernel 一维分片处理一致。

## NPU 部署与调用

部署为自定义算子包（`cmake --install` 的目录约定即算子包结构，置于 `ASCEND_OPP_PATH` 下）：

```
<ASCEND_OPP_PATH>/add_custom/
├── op_proto/lib/libcust_opsproto_rt2.0.so
└── op_impl/ai_core/tbe/op_tiling/lib/
    ├── libcust_opmaster_rt2.0.so
    └── libadd_custom_kernels.so
```

直接调用方式：链接 `libadd_custom_kernels.so`，include 生成的 `aclrtlaunch_add_custom.h`，调用

```cpp
aclrtlaunch_add_custom(blockDim, nullptr, stream, x, y, z, workspace, tiling);
```

其中 `x/y/z` 为 device 侧指针，`blockDim = 8`，`tiling` 为 op_host tiling 库产出的 tiling 数据（或自填 `totalLength = N2*N1` 的 `TilingData` 结构）。

## 实现要点

1. **向量指令**：核心计算为一条 `Add(zLocal, xLocal, yLocal, TILE_LENGTH)`，一次处理整片 128 个 half，无标量循环；尾块用 `DataCopyPad` 任意长度搬运，整片按 `TILE_LENGTH` 计算、按实际长度搬出。
2. **多核均分**：tiling 将展平总量均分到 8 个 AIV 核（`BLOCK_DIM=8`），最后一核兜底余量，任意 shape（含不可整除）均正确。
3. **TQue 标准流水线**：`VECIN`（x/y）+ `VECOUT`（z）双队列，`BUFFER_NUM=2` 双缓冲，GM 搬运与向量计算重叠执行。

关键参数（host 与 kernel 需保持一致）：

| 参数 | 值 | 位置 |
|---|---|---|
| BLOCK_DIM / USE_CORE_NUM | 8 | op_host / op_kernel |
| TILE_LENGTH | 128 | op_kernel |
| BUFFER_NUM | 2 | op_kernel |
