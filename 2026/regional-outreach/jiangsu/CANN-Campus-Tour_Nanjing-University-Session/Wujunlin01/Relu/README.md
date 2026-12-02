# Relu 算子（AscendC 框架）

基于华为昇腾 **AscendC** 框架开发的逐元素自定义算子：**Relu（Rectified Linear Unit）**。

---

## 1. 算子功能

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `Relu`（核函数名 `relu`） |
| 计算式 | `y = relu(x) = max(0, x)` |
| 输入 | 1 个：`x`，shape 为 4 维 `[N4, N3, N2, N1]` |
| 输出 | 1 个：`y`，与输入同 shape、dtype、format |
| 数据类型 | `float16` |
| 数据格式 | `FORMAT_ND`（标准稠密布局） |
| 计算方式 | 逐元素（element-wise）。ND 格式下数据内存连续，Host 侧折算为一维总元素数 `N4*N3*N2*N1` 后分核处理 |

**边界行为**（与框架原生 relu 语义一致）：

| 输入 x | 输出 y |
| --- | --- |
| `x > 0` | `x`（原样透传） |
| `x = 0` | `0` |
| `x < 0` | `0` |

## 2. 适用环境

| 项目 | 要求 |
| --- | --- |
| 操作系统 | Linux（CANN 工具包不支持在 Windows 上编译） |
| CANN 工具包 | CANN 7.x / 8.x（含 AscendC 开发套件） |
| 芯片 | Ascend910B（默认，`AddConfig("ascend910b")`）；如需 310 / 910 / 910C，请同步修改 `op_host/relu.cpp` 中的 `AddConfig` 与 `build.sh` 的 `SOC_VERSION` |
| 构建工具 | cmake ≥ 3.16、CANN 自带编译工具链 |
| 单元测试 | python3 + numpy（离线测试，无需 NPU） |
| 端到端验证 | torch + torch_npu（仅 NPU 端到端验证需要） |

## 3. 工程结构

```
Relu/
├── CMakeLists.txt            # 顶层构建配置
├── build.sh                  # 构建入口（一键编译）
├── README.md                 # 本说明
├── op_host/                  # Host 侧（运行在 CPU）
│   ├── CMakeLists.txt        # 编译原型注册库与 tiling 库
│   ├── relu.cpp              # 算子原型注册 + shape/dtype 推导 + Tiling 分片策略
│   └── relu_tiling.h         # Host/Kernel 共用的 Tiling 数据结构
├── op_kernel/                # Kernel 侧（运行在 NPU AICore/AIV）
│   ├── CMakeLists.txt        # 经 ascendc_library 编译核函数
│   └── relu_kernel.cpp       # 核函数实现（五段式流水线）
└── scripts/                  # 辅助脚本与测试/验证脚本
    ├── run_test.sh           # 一键：构建 + 离线单元测试
    ├── test_relu.py          # 离线单元测试（tiling 分片镜像 + relu golden 校验）
    └── test_npu.py           # NPU 端到端验证（torch_npu，算子部署后执行）
```

**Host 与 Kernel 的职责分工**：

1. Host（`op_host/relu.cpp`）：注册算子原型（1 输入 1 输出、`DT_FLOAT16`、`FORMAT_ND`），绑定 `TilingFunc` 完成两级分片（核间 × 核内 tile），并把分片参数序列化传给 Kernel；
2. Kernel（`op_kernel/relu_kernel.cpp`）：解析 tiling 参数，按 `CopyIn → Compute → CopyOut` 流水线逐 tile 搬运与计算，把 `max(0, x)` 的结果写回 GM。

## 4. 实现要点

1. **两级分片（Tiling）**：`TilingFunc` 通过平台 API 获取 AIV 核数与 UB 大小：
   - `blockLength = ceil(totalLength / aivNum)`，核间均分（向上取整，最后一核兜底余量）；
   - `tileLength` 按 UB 容量反推（每元素 12 字节含双缓冲，留 20% 余量），向上对齐到 256 元素（512 字节，满足 `DataCopy` 的 32 字节对齐约束）；
   - 任意 4 维 shape（含不可整除）均正确，无重叠、无遗漏。
2. **双缓冲流水线**：`BUFFER_NUM=2`，`CopyIn / Compute / CopyOut` 三级流水，MTE 搬运与向量计算重叠执行。
3. **向量化计算**：`Duplicate(zero, 0, len)` 填充零常量 buffer，`Max(y, x, zero, len)` 一条向量指令整片求 `max(0, x)`，无标量循环。
4. **尾块处理**：对齐 tile 走 `DataCopy`；非对齐尾块走 `DataCopyPad` 由硬件自动补齐 32 字节，搬出时按实际长度截断，缓冲区内 padding 数据不会写回 GM。

## 5. 编译命令

```bash
# 1. 设置 CANN 环境（按实际安装路径调整）
export ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest
source ${ASCEND_CANN_PACKAGE_PATH}/bin/setenv.bash

# 2. 一键编译（默认 Ascend910B1，可传参指定型号）
cd Relu
bash build.sh Ascend910B1

# 或手动 cmake:
mkdir -p build_out && cd build_out
cmake .. -DASCEND_CANN_PACKAGE_PATH=${ASCEND_CANN_PACKAGE_PATH} -DSOC_VERSION=Ascend910B1
cmake --build . -j16
```

**构建产物**（`build_out/`）：

| 产物 | 说明 |
| --- | --- |
| `libcust_opsproto_rt2.0.so` | 算子原型注册库 |
| `libcust_opmaster_rt2.0.so` | Tiling 库 |
| `librelu_kernels.so` | Kernel 侧动态库（含 `aclrtlaunch_relu` 拉起接口） |

## 6. 验证方法

### 6.1 离线单元测试（无需 NPU）

```bash
# 一键：构建 + 单元测试
bash scripts/run_test.sh

# 仅运行单元测试
python3 scripts/test_relu.py
```

覆盖内容：
- **tiling 分片逻辑**（镜像 `op_host`/`op_kernel` 实现）：核间分片不重叠、无遗漏、尾块兜底；tile 长度对齐与核内分片覆盖；
- **relu 数学正确性**：float16 golden 数据（正负混合随机值 + 0/最大/最小量级边界值），逐元素精确比较；
- **数据布局**：float16 二进制落盘回读一致性、ND 4 维行主序展平顺序。

### 6.2 NPU 端到端验证（需要 NPU）

1. 先执行 `bash build.sh` 编译成功；
2. 将构建产物部署到 CANN 算子目录（或导出 `ASCEND_OPP_PATH` 指向算子目录），部署方式见 [第 7 节](#7-部署与调用npu)；
3. 运行验证脚本，与 `torch.relu` 逐元素精确比较：

```bash
# 默认多组 4 维 shape（含不可整除的非对齐 case）
python3 scripts/test_npu.py

# 自定义 shape [N4, N3, N2, N1]
python3 scripts/test_npu.py 2 4 6 8
```

### 6.3 精度说明

`relu(x) = max(0, x)` 在 float16 下是**精确选择**运算，无算术舍入误差，因此验证采用逐元素精确比较（`torch.equal` / `np.array_equal`），不使用容差。

## 7. 部署与调用（NPU）

本工程为简化版（不含 msopgen 生成的 framework/cmake 辅助目录）。如需以自定义算子包方式部署到 `ASCEND_OPP_PATH`，推荐用 `msopgen` 生成标准算子工程骨架，再把本工程的 `op_host/`、`op_kernel/` 实现替换进去再编译：

```bash
${ASCEND_CANN_PACKAGE_PATH}/python/site-packages/bin/msopgen gen -i relu.json \
    -c ai_core-Ascend910B1 -lan cpp -out ReluProject
```

部署后两种调用方式：

- **torch_npu**：`y = torch_npu.npu_relu(x)`（见 `scripts/test_npu.py`）；
- **aclnn**：链接 `librelu_kernels.so`，include 生成的 `aclnn_relu.h`，调用两段式接口 `aclnnReluGetWorkspaceSize` + `aclnnRelu`。

> **命名冲突提示**：CANN 内置算子库已存在同名 relu 算子。若本自定义算子与内置算子在同一环境中注册发生冲突，可将算子类型名与核函数名改为不冲突的名称（如 `ReluCustom` / `relu_custom`，同步修改 `op_host/relu.cpp`、`op_kernel/relu_kernel.cpp` 与 `op_host/relu_tiling.h` 中的 `REGISTER_TILING_DATA_CLASS` 首参），重新编译部署即可。
