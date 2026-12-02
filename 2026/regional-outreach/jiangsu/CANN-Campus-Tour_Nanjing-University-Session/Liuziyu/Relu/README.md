# Relu 算子 (Ascend C)

基于 Ascend C 的逐元素线性整流（ReLU）自定义算子：`y = max(0, x)`

- **算子名**：`Relu`（核函数名 `relu`）
- **输入**：`x`，float16，ND，4 维 shape `[N4, N3, N2, N1]`
- **输出**：`y`，与 `x` 同 dtype、同 shape
- **计算**：`y[i] = max(0, x[i])`

## 目录结构

```
Relu/
├── CMakeLists.txt            # 顶层构建配置
├── build.sh                  # 构建入口脚本
├── README.md                 # 本说明
├── op_host/                  # Host 侧实现
│   ├── CMakeLists.txt        # 编译原型注册库与 tiling 库
│   ├── relu.cpp              # 算子注册 + tiling 策略
│   └── relu_tiling.h         # host/kernel 共用 tiling 结构
├── op_kernel/                # Kernel 侧实现
│   ├── CMakeLists.txt        # 经 ascendc_library 编译核函数
│   └── relu.cpp              # 核心实现
└── scripts/
    ├── run_test.sh           # 一键脚本: 构建 + 测试
    └── test_relu.py          # Python 单元测试
```

## 实现要点

1. **Tiling（op_host）**：4 维 shape 展平为总元素数 `N4*N3*N2*N1`，均分给 8 个 AIV 核（`BLOCK_DIM=8`），最后一核兜底余量，任意 shape（含不可整除）均正确。
2. **向量指令（op_kernel）**：核心计算为单条 `AscendC::Relu(yLocal, xLocal, TILE_LENGTH)`，内置单目向量指令一次处理整片 128 个 half，无标量循环。
3. **尾块处理**：尾片用 `DataCopyPad` 按实际长度搬运，计算按整片执行，搬出时截断为实际长度。
4. **TQue 标准流水线**：`VECIN`（x）+ `VECOUT`（y）双队列，`BUFFER_NUM=2` 双缓冲，GM 搬运与向量计算重叠执行。

关键参数（host 与 kernel 需保持一致）：

| 参数 | 值 | 位置 |
|---|---|---|
| BLOCK_DIM / USE_CORE_NUM | 8 | op_host / op_kernel |
| TILE_LENGTH | 128 | op_kernel |
| BUFFER_NUM | 2 | op_kernel |

## 适用环境

| 项目 | 要求 |
|---|---|
| 操作系统 | Linux（Ubuntu / CentOS / EulerOS 等 CANN 支持的平台） |
| CANN 工具包 | CANN 8.x（含 Ascend C SDK 与 `bin/setenv.bash` 环境脚本） |
| 硬件 | Atlas A2 系列（Ascend910B，如 Atlas 800I A2），默认 `SOC_VERSION=Ascend910B1` |
| 构建工具 | cmake ≥ 3.16、g++ |
| 测试工具 | Python 3.6+ 及 `numpy`（单元测试无需 NPU） |

## 编译

```bash
# 1. 环境（按实际安装路径）
export ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest
source ${ASCEND_CANN_PACKAGE_PATH}/bin/setenv.bash

# 2. 编译（默认 Ascend910B1, 可传参指定型号）
cd Relu
bash build.sh Ascend910B1

# 或手动:
mkdir -p build_out && cd build_out
cmake .. -DASCEND_CANN_PACKAGE_PATH=${ASCEND_CANN_PACKAGE_PATH} -DSOC_VERSION=Ascend910B1
cmake --build . -j16
```

产物（`build_out/`）：

| 产物 | 说明 |
|---|---|
| `libcust_opsproto_rt2.0.so` | 算子原型注册库 |
| `libcust_opmaster_rt2.0.so` | tiling 库 |
| `libRelu_kernels.so` | kernel 侧动态库（含 `aclrtlaunch_relu` 拉起接口） |

## 验证方法

```bash
# 一键: 构建 + 单元测试
bash scripts/run_test.sh Ascend910B1

# 仅单元测试 (tiling 分核逻辑 + golden 数学校验 + 4维 ND 布局, 无需 NPU)
python3 scripts/test_relu.py

# 或用 pytest 运行
pytest scripts/test_relu.py -v
```

单元测试覆盖：

1. **tiling 分核镜像校验**：按 op_host / op_kernel 的 `Init` 逻辑镜像 8 核分片，校验分片不重叠、无遗漏、尾块兜底（含不可整除 shape 与多种 4 维乘积）；
2. **golden 数学校验**：生成 4 维 `[N4, N3, N2, N1]` 随机 float16 数据（含正负值与边界值 0 / ±最大最小值），校验 `y == max(0, x)` 与 golden 一致且 dtype / shape 正确；
3. **ND 布局校验**：校验 4 维数据按行主序展平与 kernel 一维分片处理一致，二进制落盘/回读一致。

### NPU 实机验证（可选）

将本工程按自定义算子包部署到 `ASCEND_OPP_PATH` 后，可通过 `aclrtlaunch_relu` 调用：

```cpp
aclrtlaunch_relu(blockDim, nullptr, stream, x, y, workspace, tiling);
```

其中 `x/y` 为 device 侧 `uint8_t*` 指针，`tiling` 为 op_host tiling 库产出的 tiling 数据（或自填 `totalLength` 的 `ReluTilingData` 结构）。

## 部署说明（可选）

本工程为简化版（不含 msopgen 生成的 framework/cmake 辅助目录）。如需以自定义算子包方式部署到 `ASCEND_OPP_PATH`，推荐：

```bash
# 用 msopgen 生成完整工程后, 将本工程 op_host/op_kernel 实现拷入再编译
${ASCEND_CANN_PACKAGE_PATH}/python/site-packages/bin/msopgen gen -i relu.json \
    -c ai_core-Ascend910B1 -lan cpp -out ReluProject
```
