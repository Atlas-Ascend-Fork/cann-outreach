# atanh 算子工程

基于 **AscendC** 框架实现的 `atanh`（双曲正切反函数）算子工程。

## 1. 算子功能

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `atanh` |
| 数学定义 | `atanh(x) = 0.5 * ln((1 + x) / (1 - x))`，定义域 `x ∈ (-1, 1)` |
| 输入 | 1 个 4 维 `float16` 张量，如 `[N4, N3, N2, N1]` |
| 输出 | 1 个与输入同形状的 4 维 `float16` 张量 |
| 数据格式 | ND |
| 计算方式 | 逐元素（element-wise）计算，按 AICore 切分、按 UB block 逐块搬运与计算 |

## 2. 工程结构

```
atanh/
├── build.sh              # 构建入口
├── CMakeLists.txt        # 构建配置（根）
├── README.md             # 本文档
├── op_host/              # Host 侧实现与 tiling
│   ├── CMakeLists.txt
│   ├── atanh_tiling.h    # Host/Kernel 共享的 TilingData 结构
│   └── atanh.cpp         # 算子注册 + tiling 计算
├── op_kernel/            # Kernel 侧实现
│   ├── CMakeLists.txt
│   └── atanh_kernel.cpp  # AscendC 核函数（CopyIn/MAdd/CopyOut）
└── scripts/              # 辅助脚本与测试/验证脚本
    ├── test_atanh.py     # NPU 精度验证脚本
    └── verify_structure.sh  # 目录结构交付校验脚本
```

## 3. 适用环境

| 依赖 | 说明 |
| --- | --- |
| 硬件 | 昇腾 AI 处理器（如 Ascend 910B / Ascend 310B 等，视 `CANN_SOC_VERSION` 而定） |
| 软件 | CANN 工具包（含 AscendC 编程框架，`ascend-toolkit`） |
| 语言 | C++17 |
| 数据类型 | `float16`（半精度） |
| 测试环境 | Python + `torch` + `torch_npu`（仅验证脚本需要） |

> 不同 CANN 版本的头文件路径与 AscendC 编译器路径可能略有差异，构建时如报错可按实际安装路径调整 `CMakeLists.txt` 中的 `CANN_ASCENDC_COMPILER` 与 `target_include_directories`。

## 4. 编译命令

```bash
cd atanh

# 默认构建（标准 CANN 安装路径 + Ascend910B）
./build.sh

# 或指定 CANN 路径与芯片型号
CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest \
CANN_SOC_VERSION=Ascend910B \
./build.sh
```

构建产物：
- `op_host`：Host 侧共享库（tiling 逻辑），安装到 CANN `lib64`；
- `op_kernel`：AscendC 核函数 `.o`，安装到 CANN custom 算子 kernel 目录。

## 5. 验证方法

### 5.1 NPU 精度验证

```bash
cd atanh
python scripts/test_atanh.py

# 自定义容差
ATOL=2e-2 RTOL=2e-2 python scripts/test_atanh.py
```

脚本会构造多个 4 维 `float16` 输入（含不能整除 AICore 数的不规则 shape），
在 NPU 上运行 `atanh`，并与 CPU 参考实现 `torch.atanh` 对比，输出各用例的
最大绝对误差 / 最大相对误差及 PASS/FAIL。

### 5.2 目录结构交付校验

```bash
cd atanh
bash scripts/verify_structure.sh
```

校验工程根目录是否只包含约定的 6 项，且不含 `.git/`、缓存、编译产物、日志、
压缩包等无关文件。

## 6. 实现要点

- **Host 侧（`op_host/atanh.cpp`）**：读取输入 4 维形状计算元素总数，按 AICore
  数量均匀切分（最后一个 AICore 承接余数），每个 AICore 内再按 `blockDim`
  切分为若干 block，序列化为 `TilingData` 供 Kernel 读取。
- **Kernel 侧（`op_kernel/atanh_kernel.cpp`）**：按 `TilingData` 确定当前 AICore
  的元素范围，逐块 `CopyIn` 到 UB，用 `MAdd` 完成
  `1+x`、`1-x`、相除、`ln`、乘 `0.5` 五步向量计算，再 `CopyOut` 回 GM。
  常量 `1` 与 `0.5` 预先 `Fill` 进 UB 常量缓冲区。
