# atanh_custom — Ascend C 反双曲正切算子

## 算子定义

| 项目 | 说明 |
|------|------|
| 算子名称 | `atanh_custom` |
| 功能 | 逐元素反双曲正切：`z = atanh(x)` |
| 输入 | `x`：4 维张量 `[N4, N3, N2, N1]`，float16，ND 格式 |
| 输出 | `z`：4 维张量 `[N4, N3, N2, N1]`，float16，ND 格式 |
| 框架 | Ascend C（CANN） |

## 目录结构

```
atanh_custom/
├── op_kernel/
│   ├── atanh_custom_op_kernel.c      # 算子 kernel（Ascend C 设备端代码）
│   └── atanh_custom_tiling_data.h    # Tiling 数据结构（host/kernel 共用）
├── op_host/
│   └── atanh_custom_tiling.h       # host 侧 Tiling API（size = N4*N3*N2*N1）
├── scripts/
│   └── build_kernel.sh             # ccec 编译脚本
├── build.sh                        # 编译入口（调用 scripts/build_kernel.sh）
├── CMakeLists.txt                  # CMake 构建（自定义目标调用 build.sh）
└── README.md
```

## 实现要点

- 4 维 `[N4, N3, N2, N1]` 的逐元素运算等价于对展平后的 `N4*N3*N2*N1` 个元素
  做 1 维处理，kernel 只需处理元素总数（由 host tiling 计算并下发）。
- 采用 `DataCopy(GM→local) → Atanh → DataCopy(local→GM)` 的向量核流水线写法：
  分块大小 `BLOCK_SIZE = 4096`（编译期常量），`while` 循环处理任意长度，
  末尾不足一块的部分按实际长度处理，保证任意 `N4*N3*N2*N1` 都正确。
- 逐元素计算直接调用 Ascend C 内置高阶 API `Atanh`（向量核原生支持 half）。
- ND 格式为连续内存布局，逐元素运算无需任何格式转换。
- 数学上 `atanh(x)` 定义域为 `(-1, 1)`，输入超出该范围时结果为 NaN，
  与硬件/库行为一致。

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
cd atanh_custom
./build.sh

# 310B 平台
DEVICE=Ascend310P3 ./build.sh
```

`build.sh` 内部实际执行的编译命令（即 ccec 直接调用）：

```bash
ccec -c op_kernel/atanh_custom_op_kernel.c \
     -o build/atanh_custom_op_kernel.o \
     --ccec-device=Ascend910B1 \
     --ccec-kernel \
     --ccec-verbose
```

产物：`build/atanh_custom_op_kernel.o`（可被算子运行框架加载的 kernel 目标文件）。

### 说明

- `--ccec-device` 按实际芯片选择：910B 系列用 `Ascend910B1`，310B 用
  `Ascend310P3` 等，以本机 `ccec --help` 支持的设备列表为准。
- 若要将算子注册进完整算子库（op def / proto / 注册表），还需按所用 CANN
  版本补充 op host 注册代码；本目录已包含算子核心交付物：kernel + tiling + 编译命令。
- `op_host/atanh_custom_tiling.h` 中取形状的 API 在不同 CANN 版本可能略有差异，
  如编译算子库时遇到接口不一致，只需调整取 shape 的方式，`size` 填充逻辑不变。
