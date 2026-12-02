# Relu 算子（AscendC）

## 一、算子功能

`Relu` 算子实现逐元素整流线性单元（Rectified Linear Unit）激活函数：

```
y = max(0, x)
```

- **算子名称**：`Relu`
- **输入**：1 个，`x`，数据类型 `float16`，数据格式 `ND`
- **输出**：1 个，`y`，数据类型 `float16`，数据格式 `ND`，shape 与输入相同
- **Shape**：4 维 `[N4, N3, N2, N1]`（如 `[4, 3, 2, 1]`），Kernel 侧按展平后的一维数据逐元素计算

## 二、适用环境

| 项目 | 要求 |
|------|------|
| 硬件 | Atlas 系列 AI 处理器（Ascend AI Core） |
| 软件 | CANN Toolkit（ascend-toolkit），版本需支持 Ascend C 算子开发 |
| 操作系统 | Linux（aarch64 / x86_64 均可） |
| 依赖 | CMake >= 3.12、GCC（支持 C++14）、Python 3（仅验证脚本使用 numpy） |

## 三、工程结构

```
Relu/
├── op_host/                  # Host 侧实现
│   ├── relu_tiling.h         # tiling 数据结构定义
│   ├── relu_tiling.cpp       # tiling 切分与核数划分逻辑
│   └── relu.cpp              # 算子注册（InferShape / InferDataType）
├── op_kernel/                # Kernel 侧实现
│   └── relu.cpp              # AscendC kernel，double buffer 流水 + C::Maximum 实现
├── scripts/                  # 辅助脚本
│   └── gen_and_verify.py     # 输入数据生成与结果验证脚本
├── build.sh                  # 构建入口脚本
├── CMakeLists.txt            # 构建配置
└── README.md                 # 本说明文件
```

## 四、编译命令

在工程根目录执行：

```bash
# 默认使用 /usr/local/Ascend/ascend-toolkit/latest
bash build.sh

# 或显式指定 CANN 工具链路径
bash build.sh /usr/local/Ascend/ascend-toolkit/latest
```

构建完成后，算子产物输出至 `output/` 目录（kernel 目标文件与 host 侧 `.so`）。

## 五、验证方法

1. 使用验证脚本生成输入数据（float16，shape `[4,3,2,1]`，包含正负值以覆盖 Relu 全部分支）：

   ```bash
   python3 scripts/gen_and_verify.py --mode gen
   ```

   生成 `scripts/input_x.bin`。

2. 在宿主工程（如自定义算子工程样例）中加载本算子并运行推理，将输出写入 `scripts/output_y.bin`。

3. 对比算子输出与 numpy 参考结果：

   ```bash
   python3 scripts/gen_and_verify.py --mode verify
   ```

   脚本以 `np.maximum(0, x)` 为参考，输出最大绝对误差；`max(0, x)` 为确定性运算，float16 精度下误差小于 `1e-4` 判定为 PASS。

> 注意：本工程仅交付源码与构建脚本，题目要求无需在本仓库内编译、运行算子或执行测试。
