# add_custom 自定义算子（Ascend C）

`add_custom` 是一个基于 **Ascend C** 实现的逐元素加法自定义算子，用于对两个输入张量执行逐元素相加：

```
z = x + y
```

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom` |
| 数学公式 | `z = x + y`（逐元素加法） |
| 输入 | `x`、`y`，均为张量 |
| 输出 | `z`，张量 |
| Shape | 2 维，`[N2, N1]`（例如 `[4, 256]`） |
| 数据类型 | `float16`（half） |
| 数据格式 | `ND` |

---

## 1. 算子功能

- 对两个同形状 `[N2, N1]` 的 `float16` 张量 `x`、`y` 逐元素相加，得到 `z`。
- Host 侧 tiling 将二维张量按元素展平后，把总元素数切分到所有可用的 AI Core 上；每个 AI Core 处理一段**连续**的元素区间。
- Kernel 侧（Ascend C）以「向量块」为单位循环：把一块 `x`、`y` 从 GM 拷到 UB → 用向量 `Add` 计算 → 把结果块从 UB 拷回 GM。
- 尾部不足一个向量块（16 个 `half`）的部分：只拷贝/写回实际剩余的字节，因此整个张量的最后一个元素不会被越界读取，奇数长度（如 `N1=333`）也能正确计算。

## 2. 适用环境

| 项 | 要求 |
| --- | --- |
| 软件 | CANN（建议 8.x），含 Host tiling 库与 Ascend C 编译器（`bisheng`） |
| 硬件 | Ascend AI 处理器（示例以 `ascend910b` 为目标板；可在 `CMakeLists.txt` / `.tikg` 中调整） |
| 操作系统 | Linux（CANN 标准运行环境） |
| 工具链 | CMake ≥ 3.13、Bash、Python3 + NumPy（验证脚本）；如需真机验证另需 PyTorch + `torch_npu` |
| 环境变量 | `ASCEND_HOME`（默认 `/usr/local/Ascend/ascend-toolkit/latest`） |

> 本目录为**纯工程文件**，不包含任何编译产物、缓存或日志；首次使用需在有 CANN 环境的机器上构建。

## 3. 目录结构

工程根目录只包含 6 项：`op_host/`、`op_kernel/`、`scripts/`、`build.sh`、`CMakeLists.txt`、`README.md`。

```
add_custom/
├── build.sh                        # 构建入口
├── CMakeLists.txt                  # 顶层构建配置
├── README.md                       # 本文件
├── op_host/                        # Host 侧实现 + 算子定义
│   ├── CMakeLists.txt              #   host tiling 库构建
│   ├── include/
│   │   └── add_custom_tiling.h     #   tiling 数据结构 + 声明
│   ├── src/op_tiling/
│   │   └── add_custom_tiling.cpp   #   tiling 实现（元素切分）
│   └── op_def/
│       └── add_custom.tikg         #   CANN 8 算子定义
├── op_kernel/
│   └── add_custom.cpp              # Ascend C Kernel 实现
└── scripts/                        # 辅助 / 测试 / 验证脚本
    ├── gen_and_verify.py           #   造数 + 验证（参考值 / 真机比对）
    └── run.sh                      #   验证入口
```

## 4. 编译命令

构建入口为根目录的 `build.sh`：

```bash
# 进入工程目录
cd add_custom

# 使用默认 CANN 路径构建（产物输出到 ./build）
./build.sh

# 指定 CANN 工具链位置
ASCEND_HOME=/usr/local/Ascend/ascend-toolkit/8.x.x ./build.sh

# 指定输出目录
./build.sh -o my_build
```

`build.sh` 内部会：
1. `source` CANN 的 `set_env.bash` 以加载环境变量；
2. `cmake` 配置 + `cmake --build` 编译 **Host tiling 库**（`op_host/`）与 **Ascend C Kernel**（`op_kernel/`，调用 `bisheng`）。

> 若当前机器未安装 CANN，`build.sh` 会给出告警并跳过设备端编译；本仓库交付时**不要求**执行编译。

## 5. 验证方法

验证脚本统一放在 `scripts/`（不另建 `test/` / `tests/`）。

### 5.1 仅参考值自检（无需 NPU / 无需构建）

在任意装有 Python3 + NumPy 的机器上：

```bash
./scripts/run.sh                      # 默认 [4, 256]
./scripts/run.sh --n2 2 --n1 333      # 奇数内维，覆盖尾部不足一向量的路径
./scripts/run.sh --out-dir ./data     # 额外保存 x / y / z_ref 的 .npy
```

脚本会：随机生成 `float16` 的 `x`、`y` → 用 `float32` 计算参考值 `z_ref = x + y` 并回退到 `float16` → 打印样例与自检结果。无 NPU 时只做参考值自检并给出提示。

### 5.2 真机端到端验证（需 CANN + 已构建算子 + NPU）

在 NPU 主机上，先 `./build.sh` 完成构建并注册算子，再运行：

```bash
./scripts/run.sh --n2 4 --n1 256
```

脚本会在 NPU 上调用 `torch.ops.add_custom(x, y)`，将设备输出与参考值逐元素比对，打印 `max_abs_error`、完全一致元素数，并给出 `PASS` / `FAIL`。

## 6. 说明

- `op_kernel/add_custom.cpp` 中的 `TilingData` 与 `op_host/include/add_custom_tiling.h` 中的 `ge::TilingData` 为**同一二进制布局**（字段顺序 / 类型一致），二者分别位于不同翻译单元，请勿改动其中一处而不同步另一处。
- 向量块常量：`VECTOR_SIZE = 16`（16 个 `half` = 1 个 32 字节向量块），Host 与 Kernel 必须保持一致。
- 本目录不含 `.git/`、`.gitignore` 等 Git 元数据，也不含缓存、编译产物、日志、压缩包；交付时请勿在仓库内执行 `git init`。
