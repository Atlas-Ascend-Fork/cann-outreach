# add_custom 算子

## 1. 算子功能

`AddCustom` 是使用 **Ascend C** 编程语言实现的逐元素加法自定义算子：对两个输入张量执行逐元素相加，返回结果张量。

数学公式：

```text
z = x + y
```

算子规格：

| 项目 | 说明 |
| ---- | ---- |
| 算子名称 | `AddCustom`（核函数入口 `add_custom`） |
| 输入 | `x`、`y`：张量 |
| 输出 | `z`：张量，`z = x + y` |
| Shape | 2 维，如 `[N2, N1]`（要求 `x`、`y` 形状相同） |
| 数据类型 | `float16` |
| 数据格式 | `ND` |

## 2. 适用环境

- 硬件：Atlas A2 训练系列产品（`ascend910b`）、Atlas 推理系列产品（`ascend310p`）等支持 Ascend C 算子的 AI 处理器
- 系统：Linux（x86_64 / aarch64）
- 软件：CANN 工具包 8.0 及以上版本（含 `ascendc_kernel_cmake` 构建模块）、CMake >= 3.16、Python 3.x（仅验证脚本需要 `numpy`）

## 3. 工程结构

```text
add_custom/
├── op_host/                  # Host 侧实现
│   ├── add_custom.cpp        # 算子原型注册、形状/类型推导、Tiling 实现
│   ├── add_custom_tiling.h   # TilingData 结构定义
│   └── CMakeLists.txt
├── op_kernel/                # Kernel 侧实现
│   ├── add_custom.cpp        # 核函数实现（CopyIn/Compute/CopyOut 流水）
│   └── CMakeLists.txt
├── scripts/                  # 辅助与验证脚本
│   ├── gen_data.py           # 生成测试数据 x.bin/y.bin/golden.bin
│   └── verify_result.py      # 比对实际输出与期望输出
├── build.sh                  # 构建入口
├── CMakeLists.txt            # 构建配置
└── README.md
```

## 4. 编译命令

在 Linux 环境下（已安装 CANN 工具包）：

```bash
# 方式一：自动探测 CANN 路径（/usr/local/Ascend/ascend-toolkit/latest）
bash build.sh

# 方式二：显式指定 CANN 软件包路径
export ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest
bash build.sh
```

编译成功后，在 `build_out/` 目录下生成自定义算子安装包 `custom_opp_<os>_<arch>.run`。执行该 `.run` 文件即可将算子部署到 CANN：

```bash
./build_out/custom_opp_*.run                 # 部署到默认 CANN 路径
# 或部署到指定路径
./build_out/custom_opp_*.run --install-path=/your/path
```

> 说明：若仅交付源码（无需编译），直接复制本工程目录即可，`build_out/` 为编译时临时产物，不属于交付内容。

## 5. 验证方法

### 5.1 生成测试数据

```bash
python3 scripts/gen_data.py --shape 8 2048 --out ./data
```

生成 `data/x.bin`、`data/y.bin`（算子输入）与 `data/golden.bin`（期望输出）。

### 5.2 运行算子

算子部署后，可通过以下任一方式运行并落盘实际输出 `result.bin`：

- 使用自动生成的 `aclnn` 单算子调用接口（C++ 或 PyTorch 调用）读取 `x.bin`、`y.bin` 执行，输出保存为 `data/result.bin`；
- 使用 `msopst` 创建并执行 ST 用例：

```bash
msopst create -i op_host/add_custom.cpp -out ./st
msopst exec -i ./st/*.json -out ./st/out
```

### 5.3 比对结果

```bash
python3 scripts/verify_result.py --result ./data/result.bin --golden ./data/golden.bin
```

比对通过（默认容差 `rtol/atol = 1e-3`）时输出 `PASS`，退出码为 0；否则输出 `FAIL` 并返回非 0 退出码。

## 6. 实现说明

- **Host 侧**：完成算子原型注册（`OpDef`），校验两输入均为 2 维、形状一致，输出数据类型推导为 `float16`；Tiling 函数按 UB 容量计算分块长度（按 16 元素对齐），写入 `TilingData` 并下发核函数。
- **Kernel 侧**：采用 `CopyIn -> Compute -> CopyOut` 三段流水与双缓冲（`BUFFER_NUM = 2`）；搬移使用 `DataCopyPad`，支持任意长度末块，因此可处理任意 2 维 float16 ND 形状；核心计算调用向量接口 `Add(zLocal, xLocal, yLocal, count)` 完成 `z = x + y`。
