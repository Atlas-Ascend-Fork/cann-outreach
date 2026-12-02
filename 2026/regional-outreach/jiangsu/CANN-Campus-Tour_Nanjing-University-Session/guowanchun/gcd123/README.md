# Gcd123 算子

基于 **AscendC 框架** 开发的求最大公约数（GCD）自定义算子。

## 1. 算子功能

- 算子名称：`gcd123`
- 功能：对两个输入张量逐元素求最大公约数（辗转相除法）
- 输入：
  - `self`（REQUIRED，float16，ND，4 维 `[N4, N3, N2, N1]`）
  - `other`（REQUIRED，float16，ND，4 维 `[N4, N3, N2, N1]`）
- 输出：
  - `out`（REQUIRED，float16，ND，shape 与 `self`、`other` Broadcast 后的 shape 一致）
- Broadcast 规则：`self` 与 `other` 每一维相等或其中一维为 1，即满足 Broadcast 关系；shape 中为 1 的维在计算时自动广播。
- 计算约定：`gcd(a, 0) = a`、`gcd(0, 0) = 0`；参与运算的元素应为可被 float16 精确表示的非负整数（测试数据取值范围 `(0, 2048)`）。

## 2. 适用环境

| 项目 | 要求 |
| ---- | ---- |
| 硬件 | Atlas 系列如 Atlas A2（Ascend910B1），可通过 `SOC_VERSION` 切换其他型号 |
| CANN Toolkit | 8.0 及以上（包含 AscendC 框架、`ascendc_library` CMake 扩展） |
| 操作系统 | Linux（x86_64 / aarch64） |
| Python | 3.7+（scripts 下脚本依赖 numpy） |

## 3. 工程结构

```
gcd123/
├── op_host/            # Host 侧实现
│   ├── gcd123.cpp      # 算子注册、Shape 推导（Broadcast）、数据类型推导、Tiling
│   └── gcd123_tiling.h # TilingData 结构定义（Host/Kernel 共用）
├── op_kernel/          # Kernel 侧实现
│   └── gcd123.cpp      # 辗转相除法逐元素求最大公约数
├── scripts/            # 辅助与验证脚本
│   ├── gen_data.py     # 测试数据与期望输出生成
│   └── verify.py       # 实际输出与期望输出校验
├── build.sh            # 构建入口
├── CMakeLists.txt      # 构建配置
└── README.md
```

## 4. 编译命令

```bash
# 默认 Ascend910B1
bash build.sh

# 指定芯片版本
bash build.sh Ascend310P3

# 指定 CANN Toolkit 路径
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
bash build.sh
```

编译产物输出到工程根目录的 `build/` 下。

## 5. 验证方法

验证脚本统一位于 `scripts/`：

```bash
# 1. 生成测试数据（self/other/golden.bin，默认 shape 为 self=[2,3,4,5]、other=[1,3,4,1]）
python3 scripts/gen_data.py --shape 2,3,4,5 --other-shape 1,3,4,1 --out-dir ./data

# 2. 在昇腾环境运行算子后，得到实际输出 ./data/out.bin

# 3. 逐元素比对实际输出与期望输出（float16 精确相等）
python3 scripts/verify.py --out ./data/out.bin --golden ./data/golden.bin
```

`verify.py` 全部元素一致时打印 "校验通过" 并以 0 退出，否则打印不一致元素并以 1 退出。
