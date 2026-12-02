# InplaceRsqrt 算子（AscendC，原位 1/sqrt(x)）

对输入张量 `self` 的每个元素计算 `1 / sqrt(x)`，并将结果 **直接写回 `self` 所对应的内存**（原位，in-place），不产生额外的输出张量副本。

## 1. 算子功能

- **计算公式**：`out[i] = 1 / sqrt(self[i])`，结果原地覆盖 `self`。
- **数据类型**：`float16`（`half`）。
- **数据格式**：`ND`。
- **张量维度**：4 维，形如 `[N4, N3, N2, N1]`（逐元素运算，与具体维度取值无关，仅需 4 维）。
- **Kernel 入参**：输入张量 `self`（`LocalTensor<half>` 语义，AscendC 中表现为 GM 上的输入，kernel 读入本地内存计算后写回原地址）。
- **输出**：与输入同形状、同类型，即 `self` 本身（原位覆盖）。

## 2. 实现要点

- **全程向量化、无标量循环**：计算链为
  `MTE2 搬运 → UpConvert(half→float32) → Sqrt → Div(1.0, ·) → DownConvert(float32→half) → MTE3 写回`。
  其中 `Sqrt` + `Div(1.0, ·)` 构成 `1/sqrt(x)` 的**等效向量实现**（等价于 `vrsqrt` 向量指令）；
  kernel 内的 `while` 是**按块（block）分批**的数据并行循环，每批用向量指令一次处理 `BLOCK_ELEM` 个元素，
  而非逐元素标量循环。
- **流水线重叠**：使用 `TPipe` + `TQue`（`QuePosition::CC`）组织 MTE2/MTE3 搬运与向量计算的重叠。
- **多核切分**：Tiling 按可用 AI Core 数（`blockDim`）把元素总数均分，每个 Core 处理 `blockLen` 个元素；
  kernel 内部再按固定块长（`BLOCK_ELEM = 8192` 个 half = 16KB）分批搬运，避免越界并适配 UB 大小。
- **原位安全**：采用「先整块读入本地、计算、再整块写回」的方式，读与写在不同缓冲之间进行，
  避免 in-place 读写别名冲突。

## 3. 适用环境

- **CANN**：8.0.RC1 及以上（AscendC 编程框架）。
- **处理器**：Ascend AI Core（A2 / A3 系列），支持向量 `Sqrt`/`Div` 指令与 `half` 数据类型。
- **操作系统**：Linux（构建与运行）。
- **工具链**：CANN 自带的 NPU 工具链（`npu-compiler` / `op_build`）。

## 4. 目录结构

工程根目录**只包含 6 项**：`op_host/`、`op_kernel/`、`scripts/`、`build.sh`、`CMakeLists.txt`、`README.md`。

```
InplaceRsqrt/
├── build.sh                     # 构建入口
├── CMakeLists.txt               # 构建配置（顶层）
├── README.md                    # 本文档
├── op_host/                     # Host 侧实现 + Tiling
│   ├── CMakeLists.txt
│   ├── inc/
│   │   ├── common.h             # 公共常量（算子名 / kernel 入口名）
│   │   └── inplace_rsqrt_tiling.h   # Tiling 数据结构（与 Kernel 侧保持一致）
│   └── src/
│       ├── inplace_rsqrt_tiling.cpp  # Tiling 实现
│       └── op_graph/
│           ├── CMakeLists.txt
│           └── inplace_rsqrt.cc      # 图（GE）算子注册
├── op_kernel/                   # Kernel 侧实现
│   ├── CMakeLists.txt
│   └── src/
│       ├── inplace_rsqrt_tiling.h    # Tiling 数据结构（与 Host 侧一致）
│       └── inplace_rsqrt_kernel.cpp  # AscendC Kernel
└── scripts/                     # 辅助 / 测试 / 验证脚本
    ├── setup_env.sh             # 加载 CANN 环境
    └── test_inplace_rsqrt.py    # 数值验证脚本
```

## 5. 编译命令

前置：已安装 CANN，并导出 `ASCEND_TOOLKIT_HOME`（指向 `ascend-toolkit` 根目录，
例如 `/usr/local/Ascend/ascend-toolkit/latest`）。

```bash
cd InplaceRsqrt

# 方式一：一键构建（推荐）
export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
bash build.sh

# 方式二：手动 CMake 构建（等价于 build.sh 的核心步骤）
export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
mkdir -p build && cd build
cmake .. -DASCEND_TOOLKIT_HOME="${ASCEND_TOOLKIT_HOME}"
make -j
```

构建产物位于 `build/` 下：

- Host 侧动态库：`inplace_rsqrt_host.so`（Tiling）、`inplace_rsqrt_graph.so`（图算子注册）。
- Kernel 目标文件：`build/op_packages/inplace_rsqrt.o`（由 NPU 工具链编译）。

> 说明：AscendC kernel 需使用 CANN 的 NPU 工具链编译。`build.sh` 会调用 `npu-compiler`；
> 若你的环境使用 CANN 的 `op_build` 打包流程，可将产物目录作为输入交给 `op_build` 生成算子包（`.opkg`）。
> 不同 CANN 小版本的注册宏 / 编译器参数可能略有差异，按需微调 `op_graph/inplace_rsqrt.cc` 与 CMake 即可。

## 6. 验证方法

验证脚本统一放在 `scripts/` 下：`scripts/test_inplace_rsqrt.py`。

1. **数值正确性（脚本内已实现）**：构造 4 维 `float16` ND 张量（避免 0 / 负数），
   运行算子后与参考实现 `1 / sqrt(x)` 逐元素对比，断言最大相对误差在容差内。
2. **原位性**：断言算子执行后输入张量已被覆盖（`input.data_ptr()` 与结果指向同一块内存 / 输入值已变化）。
3. **运行方式**（需在 CANN 环境 + 已安装本算子后执行）：

```bash
export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
source "${ASCEND_TOOLKIT_HOME}/set_env.sh"
python scripts/test_inplace_rsqrt.py
```

脚本默认使用 `torch_npu`；若以其它方式注册 / 调用算子，仅需替换脚本中的算子调用一行（已用注释标出）。

## 7. 注意事项

- 输入需保证 `x > 0`（`sqrt` 与 `1/sqrt` 对 `x <= 0` 无定义 / 非有限值）。
- `op_host/inc/inplace_rsqrt_tiling.h` 与 `op_kernel/src/inplace_rsqrt_tiling.h` 的
  `InplaceRsqrtTilingData` 结构体字段顺序、大小必须保持一致（两侧各存一份，修改时同步）。
- 交付目录不包含 `.git/`、`.gitignore` 等 Git 元数据，也不包含缓存 / 编译产物 / 日志。
