# gcd123 算子（AscendC 自定义算子）

## 1. 算子功能

`gcd123` 用于计算两个输入张量按元素的最大公约数（Greatest Common Divisor, GCD）。

- **算子名称**：gcd123
- **输入**：2 个，`self`、`other`
- **输出**：1 个，`out`
- **Shape 约束**：均为 4 维，如 `[N4, N3, N2, N1]`；`self` 与 `other` 需满足 Broadcast 关系，输出 `out` 的 Shape 为二者 Broadcast 后的 Shape
- **数据类型**：float16（张量中存储整数值，如 12.0、18.0；内部转为 int32 做欧几里得辗转相除）
- **数据格式**：ND

计算示例：`self = [[8.0]], other = [[12.0, 18.0]]`（broadcast 后）→ `out = [[4.0, 6.0]]`。

## 2. 适用环境

- 硬件：华为昇腾 AI 处理器（Atlas A2 / ascend910b 系列）
- 软件：CANN Toolkit（custom算子开发版）及以上版本
- 操作系统：Linux（aarch64 / x86_64）
- 依赖：Python 3（仅测试脚本需要 numpy）

## 3. 工程目录

```
gcd123/
├── op_host/            # Host 侧实现
│   ├── gcd123.cpp          # 算子注册、Shape 推导、Tiling 实现
│   ├── gcd123_tiling.h     # TilingData 定义
│   └── CMakeLists.txt
├── op_kernel/          # Kernel 侧实现
│   ├── gcd123.cpp          # AscendC Kernel（broadcast 索引 + 辗转相除）
│   └── CMakeLists.txt
├── scripts/            # 辅助与验证脚本
│   ├── gen_data.py         # 生成输入数据与期望输出 golden
│   ├── verify_result.py    # 比对算子输出与 golden
│   └── pack_project.sh     # 打包干净交付目录
├── build.sh            # 构建入口
├── CMakeLists.txt      # 构建配置
└── README.md
```

## 4. 编译命令

```bash
# 方式一：已 source CANN 环境或使用默认安装路径 /usr/local/Ascend/ascend-toolkit/latest
./build.sh

# 方式二：显式指定 CANN 安装路径
./build.sh /usr/local/Ascend/ascend-toolkit/latest
```

构建产物输出到工程根目录的 `out/` 下。

## 5. 验证方法

```bash
# 1. 生成测试数据（默认 self=2,3,4,5，other=1,3,4,1，可自行传参指定 4 维 Shape）
python3 scripts/gen_data.py            # 生成 scripts/data/{self.bin, other.bin, golden.bin}
#    自定义 Shape: python3 scripts/gen_data.py 2,3,4,5 1,3,4,1 ./scripts/data

# 2. 按所部署环境运行算子得到输出 out.bin（参考 CANN 执行样例，将 self.bin/other.bin 作为输入）

# 3. 比对算子输出与期望结果
python3 scripts/verify_result.py       # 默认比对 scripts/data/out.bin 与 golden.bin
#    自定义路径: python3 scripts/verify_result.py /path/out.bin /path/golden.bin
```

验证通过会输出 `验证通过: N 个元素全部一致`；打包交付目录可运行 `scripts/pack_project.sh`。

## 6. 实现说明

- Host 侧：`InferShape` 逐维校验 Broadcast 关系并推导输出 Shape；`TilingFunc` 按 AI Core 数量对输出元素做按核切分，并将 4 维 Shape 与各维大小写入 TilingData。
- Kernel 侧：将两个输入整表拷入 UB；对输出每个线性下标分解出 4 维下标，按输入步长（broadcast 维步长为 0）定位输入元素，转为 int32 后做欧几里得辗转相除，结果写回 float16 输出。
- 边界约定：GCD(0, b) = b；负数取绝对值参与运算。
