# gcd123 算子说明

## 1. 算子功能

`gcd123` 是基于 AscendC 框架开发的求**最大公约数（Greatest Common Divisor, GCD）**的自定义算子。

- **输入**：`self`、`other`，2 个输入，数据类型 `float16`，数据格式 `ND`，Shape 为 4 维 `[N4, N3, N2, N1]`；
- **输出**：`out`，1 个输出，数据类型 `float16`，数据格式 `ND`；
- **Broadcast 约束**：`self` 与 `other` 的 Shape 逐维相等或其中一方为 1（满足 Broadcast 关系），`out` 的 Shape 与两输入 Broadcast 后的 Shape 一致；
- **计算语义**：float16 中的值按**整数值**参与运算，逐元素对 `self[i]` 与 `other[i]` 用欧几里得算法求 GCD，结果转回 float16 写入 `out`。输入中的值为负时按绝对值处理。

## 2. 目录结构

```
gcd123/
├── op_host/                 # Host 侧实现
│   ├── gcd123.cpp           # 算子注册（2 输入 1 输出、float16、ND）与 Shape 推导
│   ├── gcd123_tiling.h      # Tiling 数据结构定义
│   └── gcd123_tiling.cpp    # Tiling 实现（Broadcast 校验、步幅计算、分核）
├── op_kernel/               # Kernel 侧实现
│   └── gcd123.cpp           # 向量化欧几里得算法 GCD Kernel
├── scripts/                 # 辅助与验证脚本
│   ├── check_env.sh         # 构建前环境自检
│   └── verify_gcd123.py     # golden 生成 / 结果比对脚本
├── build.sh                 # 构建入口
├── CMakeLists.txt           # 构建配置
└── README.md                # 本文件
```

## 3. 适用环境

- 硬件：Atlas 系列 Ascend AI 处理器（算子配置目标 `ascend910b`，可按实际硬件在 `op_host/gcd123.cpp` 中追加 `AddConfig`）
- 软件：CANN Toolkit 8.0 及以上版本（含 `bisheng` AscendC 编译器）、CMake ≥ 3.16、GCC（支持 C++14）
- 操作系统：Linux（aarch64 / x86_64）

## 4. 编译命令

```bash
# 1. 加载 CANN 环境变量（按实际安装路径调整）
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 2. （可选）环境自检
bash scripts/check_env.sh

# 3. 构建
bash build.sh

# 清理构建产物
bash build.sh clean
```

构建产物输出至 `build/` 目录：Host 侧算子库 `libgcd123_host.so` 与 Kernel 侧目标 `gcd123.o`。

## 5. 验证方法

### 5.1 golden 数据生成与比对（scripts/verify_gcd123.py）

```bash
# 生成随机 4 维 Broadcast 用例并运行参考实现自校验
python3 scripts/verify_gcd123.py --cases 5

# 导出用例与 golden 数据（self/other 输入 + 期望输出）
python3 scripts/verify_gcd123.py --cases 5 --dump golden/

# 上板执行后，将设备侧实际输出（空白分隔整数序列）与 golden 比对
python3 scripts/verify_gcd123.py --actual actual_output.txt
```

### 5.2 验证要点

1. **Shape 推导**：构造满足 Broadcast 关系的 4 维 Shape（如 `self=[2,3,1,4]`、`other=[1,3,5,4]`），确认 `out` 的 Shape 为 `[2,3,5,4]`；
2. **非法 Shape**：构造不满足 Broadcast 关系的 Shape（如 `[2,3,4,5]` 与 `[1,1,3,1]`），应报错返回；
3. **数值正确性**：随机整数用例的设备输出与 `verify_gcd123.py` 生成的 golden 逐元素一致；
4. **边界用例**：输入含 0（约定 `gcd(a,0)=|a|`）、1、两输入互质、含负值（按绝对值处理）等。

## 6. 实现说明

- **Host 侧 Tiling**：校验两输入均为 4 维且满足 Broadcast 关系，计算输出 Shape 与两输入的广播展开步幅（广播维步幅为 0），并按核内切片大小对输出做连续分段多核划分；
- **Kernel 侧**：按输出扁平索引分片，利用广播步幅逐元素 gather 两输入；float16 → int32 后使用带迭代上界（32 次，覆盖 int32 最坏情形）的**向量化欧几里得算法**求 GCD（`Compare` + `Select` + `Mod`，无数据相关分支），结果转回 float16 连续写回。
