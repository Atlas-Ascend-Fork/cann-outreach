# Relu 算子（AscendC 自定义算子）

基于 AscendC 框架开发的昇腾 NPU 自定义算子，计算定义：**y = max(x, 0)**，逐元素计算。

## 算子规格

| 项目 | 说明 |
| ---- | ---- |
| 算子名称 | Relu |
| 输入 | `x`：1 个 |
| 输出 | `y`：1 个（shape / dtype / format 与 `x` 一致） |
| Shape | 4 维，如 `[N4, N3, N2, N1]` |
| 数据类型 | float16（fp16） |
| 数据格式 | ND（连续排布，按一维内存处理） |
| 计算单元 | AI Core（V 矢量流水 + MTE2/MTE3 搬运） |
| 默认目标芯片 | `ascend910b`（Atlas A2 系列，可修改，见下文） |
| workspace | 不需要（Tiling 中设置为 0） |

## 工程结构

```
relu
├── CMakeLists.txt            # 顶层：声明算子包、构建目标（ASCEND_SOC_SERIES）
├── build.sh                  # 编译入口（委托给 scripts/build.sh）
├── op_host                   # Host侧
│   ├── CMakeLists.txt        #   生成aclnn代码、编译Tiling库与aclnn库
│   └── relu.cpp              #   算子原型注册、InferShape/InferDataType、TilingFunc
├── op_kernel                 # 核函数（Kernel）侧
│   ├── CMakeLists.txt        #   编译Kernel
│   ├── relu.cpp              #   核函数实现（入口 relu，KernelRelu类）
│   └── relu_tiling.h         #   TilingData（Host/Kernel共享）
├── scripts                   # 工具脚本
│   ├── build.sh              #   编译
│   ├── deploy.sh             #   部署（安装.run包 + 环境变量提示）
│   ├── test.sh               #   编译并运行验证程序
│   └── clean.sh              #   清理构建产物
└── test                      # aclnn 端到端验证工程（独立编译）
    ├── CMakeLists.txt
    └── main.cpp
```

## 实现要点

### Tiling 策略（Host 侧，`op_host/relu.cpp`）

- 启动 `NUM_BLOCKS = 8` 个 AI 核（`context->SetSimdNumBlocks`）。
- `totalLength` = 输入 shape 各维元素总数（ND 连续排布）。
- 每核标称处理 `ceil(totalLength / 8)` 个元素，尾部按总长截断；
  `totalLength < 8` 时高编号核范围为空，直接空闲。
- 核内按 `TILE_LENGTH = 1024` 元素分块循环，尾块为实际剩余量。

### 核函数实现（Device 侧，`op_kernel/relu.cpp`）

- 三级流水：`GM -> UB (MTE2) -> V计算 -> UB -> GM (MTE3)`，
  使用 `SetFlag` / `WaitFlag` 管理 V、MTE2、MTE3 之间的依赖。
- 计算调用 AscendC 官方矢量 API：`AscendC::Relu(yLocal, xLocal, iterLen)`。
- UB 分配：`xLocal` + `yLocal` 各 1024 个 fp16 元素（2KB），共 4KB。

### 边界处理

- `totalLength` 不能被核数或 tile 整除：`min` 尾块逻辑统一处理，无越界。
- `totalLength < blockNum`：空范围核在 `Init` 中判定 `coreLen_ == 0`，`Process` 直接返回。
- 空张量（任一维为 0）：所有核空闲，输出保持原内容。

## 环境要求

- Linux（昇腾 NPU 服务器），CANN 8.x（`npu_op_*` CMake 接口需要较新版本 CANN，建议 8.3+ / 8.5+）
- gcc ≥ 7.5、cmake ≥ 3.19、python3
- 每次新终端先加载环境变量：`source /usr/local/Ascend/cann/set_env.sh`

> 本仓库为源码工程，**无法在 Windows 上编译**，请在带 CANN 环境的 Linux 机器上执行以下步骤。

## 编译

```bash
cd relu
bash scripts/build.sh     # 或 ./build.sh
# 等价于：
cmake -S . -B build
cmake --build build --target binary package --parallel 8
```

产物：`build/custom_opp_*.run`。

## 部署

```bash
bash scripts/deploy.sh    # 或手动：./build/custom_opp_*.run
export LD_LIBRARY_PATH=/usr/local/Ascend/cann/opp/vendors/customize/op_api/lib/:${LD_LIBRARY_PATH}
```

部署后算子库位于 `$ASCEND_OPP_PATH/vendors/customize/`（`op_api` 单算子API、`op_impl` 核函数二进制与Tiling库）。

## 验证

```bash
bash scripts/test.sh      # 或手动执行：
cd test
mkdir -p build && cd build
cmake ../ -DCMAKE_SKIP_RPATH=TRUE
make
cd ../output && ./execute_relu_op
```

预期输出 4 行用例结果（PASS）与 `test pass`：

| 用例 | shape | 元素数 | 覆盖场景 |
| ---- | ----- | ------ | -------- |
| 4D-192 | [2,3,4,8] | 192 | 均分 + 尾块 |
| 4D-1 | [1,1,1,1] | 1 | 核空闲路径 |
| 4D-32768 | [2,2,8,1024] | 32768 | 多 tile 循环 |
| 4D-34815 | [3,7,5,333] | 34815 | 奇数尾长 |

输入取 -8..8 整数值（fp16 精确表示），逐元素与 host 侧 `max(x, 0)` 精确比对。

## 修改目标芯片

以下两处必须同步修改、保持一致：

1. 顶层 `CMakeLists.txt`：`ASCEND_SOC_SERIES` 的默认值；
2. `op_host/relu.cpp`：`ops::Relu` 中 `AICore().AddConfig("...")`。

同时确认 `optiling::NUM_BLOCKS` 不超过目标芯片的 AI 核数。

## 约束与扩展说明

- 原型仅注册 `DT_FLOAT16` + `FORMAT_ND` 组合（与本需求一致）。如需支持 float 等类型，
  在 `op_host/relu.cpp` 的 `DataType({...})` 中追加即可，Kernel 侧通过 `DTYPE_X` 宏天然适配，无需改动。
- ND 格式按一维连续内存计算，4 维 shape 仅用于输出 shape 推导与 aclnn tensor 描述。
- 建议输入总元素数 < 2^31（fp16 约 4GB）。
- 若调用 Matmul 等需要系统 workspace 的高阶 API，需通过
  `platform_ascendc::PlatformAscendC` 的 `GetLibApiWorkSpaceSize` 叠加系统 workspace；
  本算子仅用基础 API，workspace 为 0。
