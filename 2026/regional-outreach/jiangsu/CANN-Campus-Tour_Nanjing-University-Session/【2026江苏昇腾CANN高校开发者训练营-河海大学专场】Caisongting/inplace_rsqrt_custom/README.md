# inplace_rsqrt — Ascend C 原位反平方根算子

## 算子定义

| 项目 | 说明 |
|------|------|
| 算子名称 | `inplace_rsqrt` |
| 功能 | 原位计算：`self = 1/sqrt(self)`，逐元素反平方根，覆盖输入张量 |
| 输入 | `self`：4 维张量 `[N4, N3, N2, N1]`，float16，ND 格式（输入即输出，原位覆盖） |
| 输出 | 无独立输出，结果直接写回 `self` 内存 |
| 框架 | Ascend C（CANN） |

## 目录结构

```
inplace_rsqrt/
├── op_kernel/
│   ├── inplace_rsqrt_op_kernel.c      # 算子 kernel（Ascend C 设备端代码）
│   └── inplace_rsqrt_tiling_data.h    # Tiling 数据结构（host/kernel 共用）
├── op_host/
│   └── inplace_rsqrt_tiling.h      # host 侧 Tiling API（size = N4*N3*N2*N1）
├── scripts/
│   └── build_kernel.sh             # ccec 编译脚本
├── build.sh                        # 编译入口（调用 scripts/build_kernel.sh）
├── CMakeLists.txt                  # CMake 构建（自定义目标调用 build.sh）
└── README.md
```

## 实现要点

- **原位（in-place）语义**：算子只有一份张量内存，计算结果 DataCopy 写回
  `self` 的原地址覆盖输入。每块先读入 local、计算完成后才写回同一 GM 位置，
  块与块之间地址不重叠，原位写回安全。
- **向量化实现**：逐元素计算调用 Ascend C 内置高阶 API `Rsqrt`，
  其底层映射到 `vrsqrt` 向量指令；分块大小 `BLOCK_SIZE = 4096`
  （编译期常量），`while` 循环批量向量化处理任意长度，避免标量循环，
  末尾不足一块的部分按实际长度处理。
- 4 维 `[N4, N3, N2, N1]` 的逐元素运算等价于对展平后的 `N4*N3*N2*N1`
  个元素做 1 维处理，元素总数由 host tiling 计算并下发。
- ND 格式为连续内存布局，逐元素运算无需任何格式转换。
- 数学上 `1/sqrt(x)` 定义域为 `x > 0`，`x <= 0` 时结果为 NaN，
  与硬件向量指令行为一致。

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
cd inplace_rsqrt
./build.sh

# 310B 平台
DEVICE=Ascend310P3 ./build.sh
```

`build.sh` 内部实际执行的编译命令（即 ccec 直接调用）：

```bash
ccec -c op_kernel/inplace_rsqrt_op_kernel.c \
     -o build/inplace_rsqrt_op_kernel.o \
     --ccec-device=Ascend910B1 \
     --ccec-kernel \
     --ccec-verbose
```

产物：`build/inplace_rsqrt_op_kernel.o`（可被算子运行框架加载的 kernel 目标文件）。

### 说明

- `--ccec-device` 按实际芯片选择：910B 系列用 `Ascend910B1`，310B 用
  `Ascend310P3` 等，以本机 `ccec --help` 支持的设备列表为准。
- 若要将算子注册进完整算子库（op def / proto / 注册表），还需按所用 CANN
  版本补充 op host 注册代码，并在 op def 中将输入声明为原位更新
  （input-update）语义；本目录已包含算子核心交付物：kernel + tiling + 编译命令。
- `op_host/inplace_rsqrt_tiling.h` 中取形状的 API 在不同 CANN 版本可能略有差异，
  如编译算子库时遇到接口不一致，只需调整取 shape 的方式，`size` 填充逻辑不变。
