# add_custom 算子工程

## 一、算子功能

`add_custom` 是一个基于 **Ascend C** 编程语言实现的逐元素加法自定义算子，数学公式为：

```
z = x + y
```

- **输入**：`x`、`y`，均为 2 维张量，Shape 形如 `[N2, N1]`，数据类型 `float16`，数据格式 `ND`。
- **输出**：`z`，与输入同 Shape、同类型（`float16`，`ND`）。
- **实现要点**：
  - Host 侧 tiling 计算元素总数 `totalLength`，按每片 8192 个元素分片下发；
  - Kernel 侧采用 `CopyIn -> Compute -> CopyOut` 流水，`double buffer`（BUFFER_NUM=2）提升搬运与计算并行度；
  - 支持尾部数据（不足一个分片）处理，任意元素总数均正确。

## 二、适用环境

| 项目 | 要求 |
| ---- | ---- |
| 硬件 | 昇腾 AI 处理器（默认 `ascend910b4`，可在 op_host 注册与构建参数中按需调整，如 `ascend910b`、`ascend310b`） |
| 操作系统 | Linux（aarch64 / x86_64 均可） |
| 软件 | CANN Toolkit 7.0 及以上版本（提供 Ascend C 编译器与头文件） |
| 依赖 | CMake >= 3.16、GCC、Python3（仅验证脚本需要 numpy） |

## 三、工程结构

```
add_custom/
├── op_host/                    # Host 侧实现
│   ├── add_custom.cpp          # 算子定义（OpDef）注册
│   ├── add_custom_tiling.cpp   # tiling 实现
│   └── add_custom_tiling.h     # TilingData 结构定义
├── op_kernel/                  # Kernel 侧实现
│   └── add_custom.cpp          # Ascend C kernel（CopyIn/Compute/CopyOut）
├── scripts/                    # 辅助与验证脚本
│   ├── gen_data.py             # 生成 float16 测试数据
│   ├── verify_result.py        # 输出结果比对（PASS/FAIL）
│   └── run_verify.sh           # 验证流程入口
├── build.sh                    # 构建入口
├── CMakeLists.txt              # 构建配置
└── README.md
```

## 四、编译命令

在工程根目录执行（需先安装 CANN Toolkit）：

```bash
# 默认目标 ascend910b4
bash build.sh

# 或显式指定 SoC 型号
bash build.sh ascend910b4
```

也可通过 CMake 直接构建：

```bash
mkdir -p build && cd build
cmake .. -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest -DSOC_VERSION=ascend910b4
make -j
```

构建产物：

- `build/libcust_ops.so` —— Host 侧算子库（算子定义 + tiling）；
- `build/kernels/add_custom.o` —— Kernel 侧目标文件。

## 五、验证方法

测试与验证脚本统一放在 `scripts/` 目录：

1. **数据级验证**（任何环境均可执行）：

   ```bash
   bash scripts/run_verify.sh 8 4096          # 参数为 [N2] [N1] [workdir]
   ```

   该脚本调用 `gen_data.py` 生成 `x.bin`、`y.bin` 与期望输出 `z_gold.bin`，并执行自检；打印 `[PASS]` 即数据链路正常。

2. **算子输出验证**：将算子在真实硬件上执行后的输出保存为 `z_out.bin`，放入工作目录后重新运行：

   ```bash
   bash scripts/run_verify.sh 8 4096 /path/to/data
   # 检测到 z_out.bin 后自动比对，输出：
   # [PASS] 最大绝对误差 x.xxxxxx 在容差范围内（rtol=1e-3, atol=1e-3）
   ```

   或直接调用比对脚本：

   ```bash
   python3 scripts/verify_result.py x.bin y.bin z_out.bin
   ```

## 六、注意事项

- 若目标 SoC 型号与默认值不同，请同步修改 `op_host/add_custom.cpp` 中的 `AICore().AddConfig(...)` 与构建参数 `-DSOC_VERSION`。
- 本工程仅包含源码与脚本，不含任何 Git 元数据、缓存或编译产物；交付时整目录复制即可。
