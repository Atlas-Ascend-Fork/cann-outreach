# add_custom 算子

基于 **Ascend C** 编写的逐元素加法算子，输入两个二维张量 `x`、`y`，输出 `z = x + y`。

## 1. 算子功能

| 项目 | 说明 |
|---|---|
| 算子名称 | `add_custom` |
| 数学公式 | `z = x + y` |
| 输入 | `x`：二维张量 `[N2, N1]`，float16，ND |
| 输入 | `y`：二维张量 `[N2, N1]`，float16，ND |
| 输出 | `z`：二维张量 `[N2, N1]`，float16，ND（Shape 与 `x` 一致） |
| 计算类型 | 逐元素向量加法 |

多核切分策略：Host 侧根据平台 AI Core 数量 `blockDim` 把总元素个数均分到各核，最后一个核承担余数；每个核内部再按 `tileNum` 分块，通过 UB 双缓冲实现 `CopyIn → Compute → CopyOut` 流水。

## 2. 适用环境

| 项目 | 要求 |
|---|---|
| 操作系统 | Linux（x86_64 / aarch64） |
| CANN Toolkit | 7.0 及以上（含 Ascend C 编译器 `bisheng`） |
| AI 处理器 | Ascend 910B / 910 系列（算子原型中已注册 `ascend910b`、`ascend910`） |
| 其他 | CMake ≥ 3.16、GCC ≥ 7.3、Python 3.7+（仅校验脚本需要） |

## 3. 工程结构

```
add_custom/
├── op_host/
│   ├── add_custom.cpp          # 算子原型注册、Shape/DataType 推导、Tiling 计算
│   └── add_custom_tiling.h     # Tiling 数据结构定义（BEGIN_TILING_DATA_DEF）
├── op_kernel/
│   └── add_custom.cpp          # AI Core 侧 Kernel 实现（CopyIn/Compute/CopyOut）
├── scripts/
│   └── verify_project.py       # 工程结构自检脚本
├── build.sh                    # 构建入口
├── CMakeLists.txt              # 构建配置
└── README.md
```

## 4. 编译命令

```bash
# 1. 加载 CANN 环境变量（路径按实际安装位置调整）
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 2. 进入工程目录并构建
cd add_custom
bash build.sh
```

`build.sh` 会：

1. 检查 `ASCEND_HOME_PATH` 是否存在；
2. 在 `build/` 下执行 `cmake .. && make -j`；
3. 输出生成的 `.so` 路径。

> 本题仅要求生成工程文件，无需实际编译运行；上述命令用于在装有 CANN 的 Ascend 环境上验证。

## 5. 验证方法

### 5.1 工程结构自检（无需 NPU）

在任意装有 Python 3 的环境执行：

```bash
python3 scripts/verify_project.py
```

脚本会检查根目录是否只包含规定的六项、必要文件是否齐全、是否混入 `.git` 元数据或编译产物，并打印完整文件清单。

### 5.2 算子功能验证（需 Ascend 环境）

```bash
# 编译产物加载后，用 AscendCL 调用算子：
#   aclInit -> aclrtSetDevice -> 构造 shape [N2, N1] 的 x、y
#   -> aclopExecute("add_custom", ...) -> 对比 z 与 x+y 的误差
```

期望结果：`z[i] = x[i] + y[i]`，在 float16 精度下相对误差应满足 `|z - (x+y)| <= 1e-3 * |x+y|`。

## 6. 关键设计说明

- **Shape 推导**：`InferShape` 直接复用输入 `x` 的 Shape，保证输出维度一致。
- **数据类型推导**：`InferDataType` 将输出类型设为输入类型（float16）。
- **Tiling 对齐**：`op_kernel` 中将 `tileLength` 向下对齐到 16 的整数倍（half 为 2 字节，即 32B 对齐），避免 `DataCopy` 非对齐搬运。
- **尾块处理**：最后一个 AI Core 用 `totalLength - perCore * (blockDim - 1)` 计算自己的元素个数，保证不越界。
