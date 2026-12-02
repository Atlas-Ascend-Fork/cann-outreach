# gcd123 算子工程

基于 AscendC 框架开发的最大公约数（GCD，Greatest Common Divisor）自定义算子。

## 一、算子功能

- **算子名称**：`gcd123`
- **功能**：对两个输入张量逐元素求最大公约数（欧几里得算法），结果写入输出张量。
- **输入**：`self`、`other`，2 个输入，shape 需满足 Broadcast（广播）关系，每一维相等或其中一方为 1。
- **输出**：`out`，1 个输出，shape 与 `self`、`other` 广播后的 shape 一致。
- **Shape**：4 维，如 `[N4, N3, N2, N1]`。
- **数据类型**：`float16`（half）。
- **数据格式**：`ND`。
- **计算语义**：对广播后的每个位置取 `a = self`、`b = other` 对应值，按浮点模运算实现欧几里得算法 `gcd(a, b) = gcd(b, a mod b)`，`b = 0` 时返回 `a`；对负数先取绝对值。

## 二、适用环境

- 硬件：昇腾 AI 处理器（Atlas 训练/推理系列，AscendC 支持型号）。
- 软件：CANN Toolkit（含 AscendC 编译工具链）、Python 3.x（验证脚本使用）。
- 操作系统：Linux（EulerOS / Ubuntu 等 CANN 支持的发行版）。

## 三、目录结构

```
gcd123/
├── op_host/                 # Host 侧实现
│   ├── gcd123.cpp           # 算子 tiling：shape 校验、broadcast 推导、多核切分
│   └── gcd123_tiling.h      # tiling 数据结构定义
├── op_kernel/               # Kernel 侧实现
│   └── gcd123.cpp           # AscendC Kernel：分块搬运 + 逐元素欧几里得求 gcd
├── scripts/                 # 辅助脚本与验证脚本
│   ├── build_gcd123.sh      # 编译脚本（供 build.sh / CMakeLists.txt 调用）
│   └── verify_gcd123.py     # 参考实现验证脚本（broadcast 校验 + gcd 参考用例）
├── build.sh                 # 构建入口
├── CMakeLists.txt           # 构建配置
└── README.md                # 本文件
```

## 四、编译命令

```bash
# 1. 加载 CANN 环境（按实际安装路径调整）
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 2. 构建（默认 Release，可传 Debug）
./build.sh            # 或 ./build.sh Debug
```

也可以通过 CMake 入口构建：

```bash
cmake -S . -B build && cmake --build build -j8
```

## 五、验证方法

1. **工程完整性 + 参考实现验证**（不依赖昇腾硬件）：

   ```bash
   python3 scripts/verify_gcd123.py
   ```

   该脚本会检查交付文件完整性，并运行参考实现用例：
   - 相同 shape `[2,2,2,2]` 的逐元素 gcd；
   - broadcast shape `[2,1,3,1]` 与 `[1,4,1,2]` 的广播求 gcd；
   - 不满足 broadcast 关系的 shape 应被拒绝。

2. **算子运行验证**（需昇腾环境）：编译通过后，将算子部署为自定义算子库，
   使用标准 acl 调用流程（aclCreateTensor → 执行 gcd123 → 比对输出）验证。
   输入 shape 需为 4 维且满足广播关系，dtype 为 float16，format 为 ND。
   对照示例：`gcd([6,15,10,21],[4,10,25,14]) = [2,5,5,7]`。
