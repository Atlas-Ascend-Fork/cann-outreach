# gcd123 — Ascend C 最大公约数算子

## 算子定义

| 项目 | 说明 |
|------|------|
| 算子名称 | `gcd123` |
| 功能 | 逐元素求最大公约数：`out = gcd(self, other)` |
| 输入 | `self`：4 维张量 `[N4, N3, N2, N1]`，float16，ND 格式<br>`other`：4 维张量，与 `self` 满足 broadcast 关系，float16，ND 格式 |
| 输出 | `out`：broadcast 后的 shape，float16，ND 格式 |
| 框架 | Ascend C（CANN） |

## 目录结构

```
gcd123/
├── op_kernel/
│   ├── gcd123_op_kernel.c          # 算子 kernel（Ascend C 设备端代码）
│   └── gcd123_tiling_data.h        # Tiling 数据结构（host/kernel 共用）
├── op_host/
│   └── gcd123_tiling.h             # host 侧 Tiling API（broadcast shape/stride 计算）
├── scripts/
│   └── build_kernel.sh             # ccec 编译脚本
├── build.sh                        # 编译入口（调用 scripts/build_kernel.sh）
├── CMakeLists.txt                  # CMake 构建（自定义目标调用 build.sh）
└── README.md
```

## 实现要点

- **broadcast 支持**：host tiling 逐维比较 self 与 other 的 shape，
  输出 shape 取逐维 max；每维 size 为 1 的输入该维 stride 记 0（广播维），
  否则记后缀乘积（ND 行主序）。kernel 将输出线性索引分解为 4 维坐标，
  再按各输入 stride 还原其线性偏移，支持任意 broadcast 组合
  （如同形、逐元素广播、某维广播、标量广播等）。
- **GCD 计算**：fp16 无整数语义，先把数值按绝对值四舍五入取整，
  再用欧几里得辗转相除法求最大公约数，结果转回 half 写出。
  `gcd(a, 0) = a`，结果始终非负（负数输入按绝对值处理）。
- **标量索引写法**：广播 + 逐元素索引场景使用 `__gm__` 指针直接标量读写，
  保证任意 broadcast 形状均正确；向量分块写法要求各输入同形且地址对齐，
  不适用于一般 broadcast。
- ND 格式为连续内存布局，无需格式转换。

## 编译

### 前置条件

1. 已安装 CANN toolkit（8.x），并加载环境变量：

```bash
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
```

2. 确认 `ccec` 编译器可用：

```bash
which ccec
```

### 编译命令

```bash
# 方式一：使用 build.sh（默认 910B）
cd gcd123
./build.sh

# 310B 平台
DEVICE=Ascend310P3 ./build.sh
```

`build.sh` 内部实际执行的编译命令（即 ccec 直接调用）：

```bash
ccec -c op_kernel/gcd123_op_kernel.c \
     -o build/gcd123_op_kernel.o \
     --ccec-device=Ascend910B1 \
     --ccec-kernel \
     --ccec-verbose
```

产物：`build/gcd123_op_kernel.o`（可被算子运行框架加载的 kernel 目标文件）。

### 说明

- `--ccec-device` 按实际芯片选择：910B 系列用 `Ascend910B1`，310B 用
  `Ascend310P3` 等，以本机 `ccec --help` 支持的设备列表为准。
- 若要将算子注册进完整算子库（op def / proto / 注册表），还需按所用 CANN
  版本补充 op host 注册代码；本目录已包含算子核心交付物：kernel + tiling + 编译命令。
- `op_host/gcd123_tiling.h` 中取形状的 API 在不同 CANN 版本可能略有差异，
  如编译算子库时遇到接口不一致，只需调整取 shape 的方式，
  broadcast/stride 计算逻辑不变。
