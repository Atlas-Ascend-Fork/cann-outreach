# Relu 自定义算子（AscendC）

基于 AscendC 框架开发的自定义 Relu 算子工程，采用 CANN 算子开发标准工程结构。

## 一、算子功能

Relu（Rectified Linear Unit）是最常用的激活函数之一，对输入张量逐元素计算：

```
y = max(0, x)
```

| 项目 | 说明 |
| ---- | ---- |
| 算子名称 | Relu |
| 输入 | `x`：float16，4 维 Shape `[N4, N3, N2, N1]`，ND 格式 |
| 输出 | `y`：与输入同 dtype、同 Shape、同格式 |
| 数据类型 | float16（`DT_FLOAT16`） |
| 数据格式 | ND |
| 计算逻辑 | 逐元素 `y[i] = max(0, x[i])` |

## 二、适用环境

| 项目 | 要求 |
| ---- | ---- |
| 硬件 | 昇腾 AI 处理器（默认注册 `ascend910b`，可按需在 `op_host/relu.cpp` 中修改 `AddConfig`） |
| 软件 | CANN 软件开发套件 7.0 及以上版本 |
| 操作系统 | Linux（openEuler / Ubuntu 等，昇腾支持的主流发行版） |
| 依赖 | GCC、CMake 3.16+、Python 3.x（仅测试脚本使用 numpy） |

## 三、工程结构

```
Relu/
├── build.sh                  # 编译入口脚本
├── CMakeLists.txt            # 工程编译配置
├── README.md                 # 本文件
├── op_host/                  # Host 侧实现
│   ├── CMakeLists.txt        # Host 侧编译配置（产物 liboptiling.so）
│   ├── relu.cpp              # 算子注册、Shape 推导、Tiling 实现
│   └── relu_tiling.h         # TilingData 定义
├── op_kernel/                # Kernel 侧实现
│   ├── CMakeLists.txt        # Kernel 侧编译配置
│   └── relu_ascendc.cpp      # 核函数实现（CopyIn -> Compute -> CopyOut 三级流水）
└── scripts/                  # 辅助与验证脚本
    ├── gen_data.py           # 生成 4D float16 输入数据与期望输出
    └── test_relu.py          # 算子输出与期望输出比对校验
```

## 四、编译方法

### 1. 配置环境

```bash
# 以 CANN 默认安装路径为例，请按实际环境修改
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

### 2. 编译算子

```bash
cd Relu
./build.sh
```

若 `ASCEND_HOME_PATH` 未配置，可显式指定 CANN 路径：

```bash
ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest ./build.sh
```

编译成功后在 `build_out/` 目录下生成自定义算子安装包 `custom_opp_<os>_<arch>.run`。

清理构建目录：

```bash
./build.sh clean
```

### 3. 部署算子包

```bash
./build_out/custom_opp_*.run --install-path=${HOME}
source ${HOME}/vendors/customize/bin/set_env.bash
```

## 五、验证方法

### 1. 生成测试数据（4 维 float16，默认 Shape [8, 4, 64, 64]）

```bash
cd scripts
python3 gen_data.py --shape 8 4 64 64 --out_dir ./data
```

生成文件：

- `data/x.bin`：输入数据
- `data/golden.bin`：期望输出 `max(0, x)`

### 2. 执行算子并校验

通过单算子调用方式（如 aclnn 两段式接口 `aclnnReluGetWorkspaceSize` / `aclnnRelu`）在昇腾环境执行算子，得到实际输出 `y.bin`，然后运行校验脚本：

```bash
python3 test_relu.py --output ./data/y.bin --golden ./data/golden.bin
```

输出示例（通过）：

```
元素总数   : 131072
最大绝对误差: 0.00000000
不匹配元素数: 0
[PASS] Relu 算子输出与期望结果一致
```

也可以使用 CANN 开发套件提供的 `msopst` 工具，按算子 ST 用例格式编写用例文件后在硬件环境执行测试。

## 六、实现说明

- **Host 侧**：`TilingFunc` 将 4 维 Shape 各维相乘得到总元素数 `totalLength = N4*N3*N2*N1`，按 8 个 AI Core 做多核切分（`blockLength`），核内再按约 16K 元素做 UB 分片（`tileLength`，按 32B 对齐），并通过 `SetBlockDim` / `SetTilingKey` 下发调度参数。
- **Kernel 侧**：每个核按 `GetBlockIdx()` 定位各自的 GM 数据区间，`CopyIn -> Compute（调用内置向量指令 `Relu` 实现 `y = max(0, x)`）-> CopyOut` 三级流水，双缓冲提升吞吐，尾块在核内循环中处理。
