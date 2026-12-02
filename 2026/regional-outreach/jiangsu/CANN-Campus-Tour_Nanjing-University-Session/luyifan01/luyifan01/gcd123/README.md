# Gcd123 算子

## 1. 算子功能

`Gcd123` 用于计算两个张量在 Broadcast 后逐元素的**最大公约数（Greatest Common Divisor, GCD）**，采用经典的辗转相除法实现，输入数值按整数语义处理（float16 承载）。

- 算子名称：`gcd123`
- 输入：`self`、`other`（2 个输入）
- 输出：`out`（1 个输出）
- Shape：均为 4 维 `[N4, N3, N2, N1]`；`self` 与 `other` 需满足 Broadcast 关系，`out` 的 Shape 为二者 Broadcast 后的结果
- 数据类型：`float16`
- 数据格式：`ND`

## 2. 适用环境

- 硬件：华为昇腾（Ascend）系列 AI 处理器
- 软件：CANN Toolkit（建议 `8.0.RC1` 及以上），配套的 AscendC 开发环境
- 操作系统：Linux（aarch64 / x86_64 均可）

## 3. 工程目录

```
gcd123/
├── build.sh          # 构建入口脚本
├── CMakeLists.txt    # 构建配置
├── README.md         # 本文件
├── op_host/          # Host 侧实现（算子注册、shape 推导、tiling）
│   ├── gcd123.cpp
│   └── gcd123_tiling.h
├── op_kernel/        # Kernel 侧实现（AscendC 设备代码）
│   └── gcd123.cpp
└── scripts/          # 辅助与验证脚本
    └── verify_gcd123.py
```

## 4. 编译命令

```bash
cd gcd123
source /usr/local/Ascend/ascend-toolkit/set_env.sh   # 若未设置 CANN 环境
bash build.sh               # 默认版本 8.0.RC1
# 或指定 CANN 版本
bash build.sh -v 8.0.RC1
```

构建完成后产物输出到 `build_out/` 目录。

## 5. 验证方法

验证脚本位于 `scripts/verify_gcd123.py`，用于在 Host 侧生成测试用例并用 numpy 模拟 GCD 语义、比对算子输出：

```bash
python3 scripts/verify_gcd123.py
```

脚本包含：

1. **Broadcast shape 校验**：构造多组 4 维 shape（如 `[2,3,4,5]` 与 `[1,3,4,1]`），推导 broadcast 后的输出 shape；
2. **GCD 结果比对**：随机生成 float16 整数值输入，计算期望 GCD，与算子输出逐元素比对；
3. **非法 shape 校验**：验证不满足 Broadcast 关系的输入被正确拒绝。

## 6. 结果语义说明

- 输入中的负数按绝对值处理（GCD 非负）；
- `self=0` 或 `other=0` 时结果为另一个非零值；两者均为 0 时结果为 0；
- 输入数值应为整数（在 float16 精度范围内），非整数值行为未定义。
