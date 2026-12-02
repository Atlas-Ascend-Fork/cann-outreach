# relu_custom — Ascend C ReLU 激活函数算子

## 算子定义

| 项目 | 说明 |
|------|------|
| 算子名称 | `relu_custom` |
| 功能 | 逐元素修正线性单元：`z = relu(x) = max(x, 0)` |
| 输入 | `x`：4 维张量 `[N4, N3, N2, N1]`，float16，ND 格式 |
| 输出 | `z`：4 维张量 `[N4, N3, N2, N1]`，float16，ND 格式 |
| 框架 | Ascend C（CANN） |

## 目录结构

```
relu_custom/
├── op_kernel/
│   ├── relu_custom_op_kernel.c      # 算子 kernel（Ascend C 设备端代码）
│   └── relu_custom_tiling_data.h    # Tiling 数据结构（host/kernel 共用）
├── op_host/
│   └── relu_custom_tiling.h        # host 侧 Tiling API（size = N4*N3*N2*N1）
├── scripts/
│   └── build_kernel.sh             # ccec 编译脚本
├── build.sh                        # 编译入口（调用 scripts/build_kernel.sh）
├── CMakeLists.txt                  # CMake 构建（自定义目标调用 build.sh）
└── README.md
```

## 实现要点

- 4 维 `[N4, N3, N2, N1]` 的逐元素运算等价于对展平后的 `N4*N3*N2*N1` 个元素
  做 1 维处理，kernel 只需处理元素总数（由 host tiling 计算并下发）。
- ReLU 用 `Max(x, 0)` 实现：先 `Duplicate` 生成零常量 local 张量，
  再调用 Ascend C 内置向量 API `Max` 逐元素取最大值。
- 采用 `DataCopy(GM→local) → Max → DataCopy(local→GM)` 的向量核流水线写法：
  分块大小 `BLOCK_SIZE = 4096`（编译期常量），`while` 循环处理任意长度，
  末尾不足一块的部分按实际长度处理，保证任意 `N4*N3*N2*N1` 都正确。
- ND 格式为连续内存布局，逐元素运算无需任何格式转换。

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
cd relu_custom
./build.sh

# 310B 平台
DEVICE=Ascend310P3 ./build.sh
```

`build.sh` 内部实际执行的编译命令（即 ccec 直接调用）：

```bash
ccec -c op_kernel/relu_custom_op_kernel.c \
     -o build/relu_custom_op_kernel.o \
     --ccec-device=Ascend910B1 \
     --ccec-kernel \
     --ccec-verbose
```

产物：`build/relu_custom_op_kernel.o`（可被算子运行框架加载的 kernel 目标文件）。

### 说明

- `--ccec-device` 按实际芯片选择：910B 系列用 `Ascend910B1`，310B 用
  `Ascend310P3` 等，以本机 `ccec --help` 支持的设备列表为准。
- 若要将算子注册进完整算子库（op def / proto / 注册表），还需按所用 CANN
  版本补充 op host 注册代码；本目录已包含算子核心交付物：kernel + tiling + 编译命令。
- `op_host/relu_custom_tiling.h` 中取形状的 API 在不同 CANN 版本可能略有差异，
  如编译算子库时遇到接口不一致，只需调整取 shape 的方式，`size` 填充逻辑不变。
