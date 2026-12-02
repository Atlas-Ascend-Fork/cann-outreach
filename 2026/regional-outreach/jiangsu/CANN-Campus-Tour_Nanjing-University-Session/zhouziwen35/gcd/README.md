# gcd123 算子（AscendC）

## 1. 算子功能

`gcd123` 是一个基于 AscendC 框架开发的 **GCD（Greatest Common Divisor，最大公约数）** 算子，对两个输入张量逐元素求最大公约数。

- **算子名称**：`gcd123`
- **输入**：`self`、`other`（2 个输入）
- **输出**：`out`（1 个输出）
- **Shape**：4 维，如 `[N4, N3, N2, N1]`
  - `self` 与 `other` 的 Shape 需满足 **Broadcast（广播）关系**；
  - `out` 的 Shape 与 `self`、`other` Broadcast 后的 Shape 一致。
- **数据类型**：`float16`
- **数据格式**：`ND`

由于 float16 无法直接进行取模运算，Kernel 侧将数值转回 int32 后用**辗转相除法（欧几里得算法）**求 GCD，再转回 float16 输出。

## 2. 适用环境

- 硬件：华为昇腾 AI 处理器（Atlas 系列，支持 AscendC 的 AiCore）
- 软件栈：CANN（AscendC 算子开发框架），建议 7.0 及以上版本
- 操作系统：Linux（aarch64 / x86_64）
- 依赖：CMake >= 3.16、GCC（支持 C++17）、Python 3（仅验证脚本需要，附带 numpy）

## 3. 工程结构

```
gcd123/
├── op_host/            # Host 侧实现与 tiling
│   ├── gcd123.cpp      # 算子注册、shape 推导、tiling 计算
│   └── gcd123_tiling.h # TilingData 结构定义
├── op_kernel/          # Kernel 侧实现
│   └── gcd123.cpp      # AscendC 设备侧核函数
├── scripts/            # 辅助脚本与测试/验证脚本
│   ├── test_gcd123.py  # 测试脚本（numpy 参考实现比对）
│   └── verify.sh       # 一键构建+验证脚本
├── build.sh            # 构建入口
├── CMakeLists.txt      # 构建配置
└── README.md           # 本文件
```

## 4. 编译命令

```bash
# 方式一：使用构建入口脚本（推荐）
bash build.sh

# 方式二：手动构建
source ~/Ascend/ascend-toolkit/set_env.sh
mkdir -p build_out && cd build_out
cmake ..
make -j8
```

构建产物输出到 `build_out/` 目录（包含 Host 侧算子库与 Kernel 侧二进制）。

## 5. 验证方法

```bash
# 一键构建 + 参考自检
bash scripts/verify.sh

# 仅运行测试脚本（numpy 参考实现自检，无需昇腾环境）
python3 scripts/test_gcd123.py

# 在昇腾环境部署算子后，实算比对
python3 scripts/test_gcd123.py --acl
```

测试脚本覆盖以下典型 Broadcast 用例（均为 4 维）：

| self Shape     | other Shape   | 说明       |
| -------------- | ------------- | ---------- |
| (4,3,2,5)      | (4,3,2,5)     | 完全同形   |
| (4,3,2,5)      | (1,1,1,1)     | 标量广播   |
| (1,3,1,5)      | (4,1,2,1)     | 混合广播   |
| (2,2,2,2)      | (2,1,1,2)     | 部分维广播 |

## 6. 注意事项

- 本工程仅包含源码工程文件，交付目录不含任何 Git 元数据、缓存或编译产物。
- 若 CANN 安装路径非默认（`~/Ascend/ascend-toolkit/latest` 或 `/usr/local/Ascend/ascend-toolkit/latest`），可通过 `-DASCEND_CANN_PACKAGE_PATH=<路径>` 指定。
- 输入值应在 float16 精确表示范围内（建议 ≤ 2048 的正整数），以保证 GCD 结果精确。
