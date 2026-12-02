# gcd123 —— 基于 AscendC 的最大公约数（GCD）算子

`gcd123` 是一个使用 **AscendC** 框架实现的自定义算子，功能为对两个张量按元素求
**最大公约数（Greatest Common Divisor, GCD）**。

---

## 1. 算子功能

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `gcd123`（内核函数名）/ `Gcd123`（注册名） |
| 功能 | 按元素计算最大公约数 |
| 输入 | `self`、`other`（共 2 个输入） |
| 输出 | `out`（1 个输出） |
| 数据类型 | `float16` |
| 数据格式 | `ND` |
| 张量维度 | 4 维，形状 `[N4, N3, N2, N1]` |

**计算语义**

GCD 定义在整数域上，而本算子的输入 / 输出为 `float16`。因此算子按如下规则计算：

1. 将 `self[i]`、`other[i]` 分别**向零截断取整**并取**绝对值**，得到非负整数
   `a = |trunc(self[i])|`、`b = |trunc(other[i])|`；
2. 用**欧几里得算法**求 `gcd(a, b)`；
3. 将结果转换回 `float16` 写入 `out[i]`。

边界约定：

- `gcd(0, n) = n`，`gcd(n, 0) = n`；
- `gcd(0, 0) = 0`；
- 负数按绝对值参与计算。

**广播（Broadcast）**

- `self` 与 `other` 的 Shape 需满足 NumPy 风格的逐维广播规则：对应维大小相等，
  或其中一维为 `1`。
- 输出 `out` 的 Shape 为 `self` 与 `other` 广播后的 Shape（逐维取广播结果）。

示例：

| self Shape | other Shape | out Shape |
| --- | --- | --- |
| `[2, 3, 4, 5]` | `[2, 3, 4, 5]` | `[2, 3, 4, 5]` |
| `[1, 1, 1, 5]` | `[2, 3, 4, 5]` | `[2, 3, 4, 5]` |
| `[2, 1, 4, 1]` | `[2, 3, 4, 5]` | `[2, 3, 4, 5]` |
| `[4, 1, 1, 1]` | `[1, 3, 1, 5]` | `[4, 3, 1, 5]` |

---

## 2. 适用环境

| 项目 | 要求 |
| --- | --- |
| 硬件 | 昇腾 AI 处理器（Ascend 310 / 910 系列；默认目标 `ascend910b`，可用 `--soc_version` 指定） |
| 软件 | CANN（Toolkit / Community）8.x，含 **AscendC** 算子开发框架 |
| 环境变量 | 已执行 `source <CANN>/ascend-toolkit/set_env.sh`（或设置 `CANN_PATH` / `ASCEND_HOME_PATH`） |
| 编译工具 | CMake ≥ 3.10、GCC/G++、`ccec`（AscendC 编译器，随 CANN 提供） |

> 说明：本工程只交付源码与构建 / 验证脚本，**不包含**任何编译产物、缓存、日志或压缩包。

---

## 3. 目录结构

```
gcd123/
├── op_host/                    # Host 侧实现
│   ├── CMakeLists.txt
│   └── gcd123/
│       ├── gcd123_config.json  # 算子配置（元信息）
│       ├── gcd123_def.cpp      # 算子定义与注册（Infer / Check / Tiling 入口）
│       ├── gcd123_tiling.cpp   # tiling 数据生成实现
│       └── gcd123_tiling.h     # tiling 数据结构（Host / Kernel 共享）
├── op_kernel/                  # Kernel 侧实现
│   ├── CMakeLists.txt
│   └── gcd123_kernel.cpp       # AscendC 算子内核（GCD + 广播）
├── scripts/                    # 辅助 / 测试 / 验证脚本
│   ├── test_gcd123.py          # 功能验证脚本（对比 NumPy 参考实现）
│   └── verify_gcd123.sh        # 一键验证入口
├── build.sh                    # 构建入口
├── CMakeLists.txt              # 构建配置
└── README.md                   # 本文件
```

---

## 4. 编译命令

在工程根目录（`gcd123/`）下执行：

```bash
# 默认目标 ascend910b
bash build.sh

# 指定 SoC 版本与构建类型
bash build.sh --soc_version=ascend910b --build_type=Release
```

`build.sh` 会：

1. 检查 / 加载 CANN 环境；
2. 在 `build/` 目录执行 CMake 配置与编译；
3. 生成 Host 侧算子库（`build/op_host/`）与 Kernel 侧内核（`build/op_kernel/`）。

> 编译产物输出到 `build/`，不属于交付内容，可在交付前删除。

---

## 5. 验证方法

### 5.1 一键验证

```bash
bash scripts/verify_gcd123.sh
```

该脚本会依次：加载 CANN 环境 → 构建算子 → 运行功能验证。

### 5.2 功能验证说明

`scripts/test_gcd123.py` 的验证流程：

1. 构造若干组输入（相同 Shape、逐维广播等多种组合），数据类型 `float16`；
2. 调用 `gcd123` 算子得到 `out`；
3. 用 **NumPy 参考实现**（截断取整 + 取绝对值 + 欧几里得 GCD）计算期望结果；
4. 使用 `torch.allclose` 对比，全部通过即验证成功。

参考实现（与算子语义一致）：

```python
import numpy as np

def ref_gcd(self_arr: np.ndarray, other_arr: np.ndarray) -> np.ndarray:
    a = np.abs(np.trunc(self_arr)).astype(np.int64)
    b = np.abs(np.trunc(other_arr)).astype(np.int64)
    g = np.gcd(a, b)                  # NumPy 整数 GCD
    return g.astype(np.float16)
```

> 提示：`np.gcd` 要求整数输入；本算子按“截断取整 + 绝对值”的约定与之一致。

---

## 6. 已知限制 / 说明

- 本算子面向**演示 / 教学**场景：Kernel 默认将输入整体载入 UB 后按元素计算，
  假设张量规模在 UB 容量范围内；生产环境建议沿最外层维度分块（tiling）以支持
  更大张量。
- 逐元素 GCD 为标量运算（NPU 无对应的向量 GCD 原语），故计算部分以标量循环实现。
- Kernel 中部分 AscendC 运行时接口（tiling 读取、同步原语）以目标 CANN 8.x 版本
  为准，接入不同小版本时如有 API 差异请按官方文档微调。
