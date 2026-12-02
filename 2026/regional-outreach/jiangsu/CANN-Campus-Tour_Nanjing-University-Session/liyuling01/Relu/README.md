# Relu 自定义算子（Ascend C）

基于 AscendC 框架开发的 Relu 自定义算子工程，采用 CANN 工程化算子开发模式（DDK / rt2 架构，CANN 8.0.RC2 及以上版本）。

## 算子功能

| 项目 | 说明 |
| :--- | :--- |
| 算子名称 | `Relu` |
| 计算公式 | `y = max(x, 0)`（逐元素修正线性单元） |
| 输入 | `x`：float16，4 维 Shape `[N4, N3, N2, N1]`，ND 格式 |
| 输出 | `y`：float16，与 `x` 同 Shape，ND 格式 |
| 计算单元 | AI Vector Core（AICore，ascend910b） |

## 工程结构

```
Relu/
├── build.sh                  # 构建入口脚本
├── CMakeLists.txt            # 构建配置
├── README.md                 # 本文档
├── op_host/
│   ├── CMakeLists.txt        # Host 侧构建配置（proto 库 + tiling 库）
│   ├── relu_tiling.h         # TilingData 结构定义与注册
│   └── relu.cpp              # 算子原型注册、shape/dtype 推导、Tiling 实现
├── op_kernel/
│   ├── CMakeLists.txt        # Kernel 侧构建配置（bisheng 编译）
│   └── relu.cpp              # 核函数实现（CopyIn -> Compute -> CopyOut 三级流水）
└── scripts/
    ├── gen_case.py           # 测试数据生成脚本（输入 + golden 数据）
    └── run_case.py           # 输出与 golden 精度比对脚本
```

实现要点：

- **Host 侧**：`TilingFunc` 按输入 4 维 Shape 展平计算总元素个数 `totalLength`，通过 `PlatformAscendC` 获取 AI Vector Core 核数并设置 BlockDim；数据均分到各核，每核内部分 `tileNum` 块做双缓冲流水，TilingData 通过 `REGISTER_TILING_DATA_CLASS` 注册到 `Relu` 算子。
- **Kernel 侧**：`relu` 核函数按"输入、输出、workspace、tiling"顺序取参，`GET_TILING_DATA` 解析 Tiling 参数；`KernelRelu` 类实现 `CopyIn`（GM→UB）、`Compute`（向量指令 `Max(y, x, 0)`）、`CopyOut`（UB→GM）三级流水，`BUFFER_NUM=2` 双缓冲隐藏搬运耗时。

## 适用环境

| 项目 | 要求 |
| :--- | :--- |
| 硬件 | Atlas 800T A2 / Atlas A2 系列等 Ascend 910B 系列产品 |
| CANN 版本 | CANN 8.0.RC2 / RC3 及以上（`ascend-toolkit`，DDK rt2 架构） |
| 操作系统 | Linux（x86_64 或 aarch64） |
| 依赖工具 | CMake >= 3.16、Python 3 + NumPy（测试脚本）、bash |

## 编译命令

1. 配置 CANN 环境变量（以 toolkit 安装在 `/usr/local/Ascend/ascend-toolkit/latest` 为例）：

   ```bash
   source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
   ```

2. 在工程根目录执行构建：

   ```bash
   bash build.sh
   ```

   构建完成后在 `build_out/` 生成：

   - `packages/vendors/customize/`：opp 算子包目录（proto 库、tiling 库、kernel 二进制）
   - `Relu_opp_<arch>.tar.gz`：opp 算子包压缩包

3. 常用变体：

   ```bash
   bash build.sh -t relu_kernel    # 仅编译 kernel
   ```

   路径覆盖：`bash build.sh` 默认使用 `$ASCEND_HOME_PATH`；也可在 `CMakeLists.txt` 中通过 `-DASCEND_CANN_PACKAGE_PATH=<CANN 安装路径>` 显式指定。

## 验证方法

### 1. 生成测试数据（scripts/ 目录）

```bash
cd scripts
python3 gen_case.py --shape 2 3 32 32 --out ./data
```

在 `scripts/data/` 下生成 `input_x.bin`（float16 输入）与 `golden_y.bin`（NumPy 参考实现 `y = max(x, 0)` 的期望输出）。

### 2. 执行算子（在昇腾环境）

部署 opp 包（或使用 CANN 单算子调用/acl 前端方式）加载 `Relu` 算子，将 `input_x.bin` 作为输入送入算子，得到实际输出 `output_y.bin`（float16 二进制，Shape 与输入一致）。可借助 CANN 工具链的 aclnn 单算子接口或 `msopst` 单算子测试框架拉起执行。

### 3. 精度比对（scripts/ 目录）

```bash
python3 run_case.py --output output_y.bin --golden data/golden_y.bin
```

输出示例（比对通过）：

```
  最大误差 : 0.000000
  不匹配数 : 0
[PASS] Relu 算子精度比对通过
```

### 4. 可选：CPU 域仿真验证

工程化开发模式下，可参考 CANN 文档《自定义算子开发》中"CPU 域功能验证"章节，在 CPU 侧先行运行核函数仿真，观察打屏日志排查功能问题，再进行 NPU 域验证。

## 说明

- Tiling 策略假设总元素个数可被核数整除（`totalLength / coreNum` 向下取整），构造测试数据时建议保证每核数据量充足。
- 自定义算子名称 `Relu` 与 CANN 内置同名算子存在覆盖关系，属于自定义算子插件的标准行为；本算子仅注册于 `ascend910b` 计算单元。
