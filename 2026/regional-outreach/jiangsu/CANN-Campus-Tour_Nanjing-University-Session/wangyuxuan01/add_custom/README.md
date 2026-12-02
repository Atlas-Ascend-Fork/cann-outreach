# add_custom 算子工程

基于 **Ascend C** 编程语言实现的逐元素加法自定义算子。

- 算子名称：`add_custom`
- 数学公式：`z = x + y`（逐元素相加）
- 输入：`x`、`y`，2 维张量（Shape 如 `[N2, N1]`）
- 输出：`z`，与输入同 Shape
- 数据类型：float16
- 数据格式：ND

## 目录结构

```
add_custom/
├── op_host/                  # Host 侧实现
│   ├── add_custom.cpp        # 算子原型注册、shape/类型推导、tiling 实现
│   └── add_custom_tiling.h   # tiling 数据结构定义
├── op_kernel/                # Kernel 侧实现
│   └── add_custom.cpp        # Ascend C 核函数（CopyIn-Compute-CopyOut 流水）
├── scripts/                  # 辅助脚本与测试/验证脚本
│   ├── gen_data.py           # 生成输入数据 x.bin/y.bin 与期望输出 golden.bin
│   ├── verify_result.py      # 对比实际输出 result.bin 与 golden.bin
│   ├── acl_execute_add.cpp   # 基于 ACL C 接口的算子执行（验证）程序
│   └── run_verify.sh         # 一键验证脚本
├── build.sh                  # 构建入口
├── CMakeLists.txt            # 构建配置
└── README.md
```

## 适用环境

| 项目 | 要求 |
| --- | --- |
| 硬件 | 昇腾 AI 处理器（Ascend910B / Ascend310B 系列等） |
| CANN Toolkit | 8.0 及以上版本（含 Ascend C 编译器与 ACL 运行时） |
| 操作系统 | Linux（x86_64 或 aarch64） |
| 依赖 | CMake >= 3.5.1、GCC、Python 3 + numpy（用于生成数据和校验） |

## 算子功能说明

- **op_host/add_custom.cpp**：注册算子原型（输入 `x`、`y`，输出 `z`，均为 float16/ND），实现 shape 推导与数据类型推导；tiling 函数按 8 个 AI Core、每核 8 次循环对输入进行切分。
- **op_kernel/add_custom.cpp**：核函数按「每个核处理一段数据、核内分 tile 循环」的方式，使用 double buffer 的 `CopyIn -> Compute -> CopyOut` 流水完成逐元素加法。

> 注意：当前 tiling 将元素总数均分到各核、将每段均分到各次循环，输入元素总数需能被 `BLOCK_DIM * TILE_NUM = 64` 整除（如默认 shape `[4, 16]`，共 64 个元素）。

## 编译方法

```bash
# 默认目标 Ascend910B1
bash build.sh

# 指定其他芯片型号
bash build.sh Ascend310B1
```

构建完成后，Host 侧算子库 `libadd_custom.so` 输出在 `build_out/` 目录。
如需修改 CANN Toolkit 安装路径，请编辑 `CMakeLists.txt` 中的 `ASCEND_CANN_PACKAGE_PATH`。

## 验证方法

脚本统一位于 `scripts/`，无需另建 test 目录。

1. **生成测试数据**（生成 `x.bin`、`y.bin` 与期望输出 `golden.bin`）：

   ```bash
   python3 scripts/gen_data.py --shape 4,16 --out ./data
   ```

2. **编译并运行算子执行程序**（`scripts/acl_execute_add.cpp`，基于 ACL 接口调用 `add_custom`）：

   ```bash
   bash scripts/run_verify.sh 4,16
   ```

   该脚本会依次完成：构建算子 → 生成数据 → 编译执行程序 → 执行算子得到 `result.bin`。

3. **校验结果**（也可单独执行）：

   ```bash
   python3 scripts/verify_result.py --golden ./data/golden.bin --result ./data/result.bin
   ```

   校验通过会输出 `Verify passed`；失败则输出最大误差并返回非零退出码。

## 注意事项

- 本工程交付时不包含任何 Git 元数据、缓存或编译产物；`build/`、`build_out/`、`data/` 目录为编译/验证时按需生成。
- 如需适配其他数据类型或更高维度，可在 tiling 函数与 Kernel 中相应扩展。
