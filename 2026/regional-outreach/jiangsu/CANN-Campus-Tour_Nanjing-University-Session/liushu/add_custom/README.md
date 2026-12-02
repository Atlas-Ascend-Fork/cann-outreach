# AddCustom 算子（Ascend C 直调）

## 1 功能说明

逐元素加法算子，Ascend C 实现，Host 侧直接拉起 Kernel 执行（直调），不依赖算子入库。

**计算公式**

```
z[i] = x[i] + y[i]
```

| 项目 | 说明 |
| --- | --- |
| 输入 | `x`、`y`，数据类型 `float16`，格式 ND |
| 输出 | `z`，数据类型 `float16`，格式 ND |
| 支持 Shape | `[1,1,1,128]`、`[1,4,32,64]`、`[8,16,32,32]`，任意同构 4 维 Shape 均可（内部按一维展平处理） |
| 精度标准 | `rtol = 1e-3`，`atol = 1e-4` |

## 2 目录结构

```
add_custom/
├── op_host/                      Host 侧：Tiling 计算、内存申请、Kernel 拉起、结果回写
│   ├── add_custom.asc            含 main 入口的直调主程序
│   └── data_utils.h              二进制文件读写工具
├── op_kernel/                    Kernel 侧：Device 上真正执行的向量计算
│   ├── add_custom_kernel.asc     KernelAdd 类 + 核函数 entry
│   └── add_custom_tiling.h       Tiling 结构体与分块常量（Host/Kernel 共用）
├── scripts/                      测试与验证脚本
│   ├── gen_data.py               生成输入与 golden 数据
│   ├── golden.py                 numpy 参考实现
│   └── verify_result.py          精度校验
├── build.sh                      构建入口（编译 + 运行 + 校验一键执行）
├── CMakeLists.txt                构建配置（ASC 语言工程）
└── README.md                     本文件
```

根目录第一层严格只有 `op_host`、`op_kernel`、`scripts` 三个文件夹和 `build.sh`、`CMakeLists.txt`、`README.md` 三个文件。

## 3 环境要求

| 项目 | 要求 |
| --- | --- |
| 硬件 | Ascend 910B 系列（`--npu-arch=dav-2201`） |
| 软件 | CANN Toolkit（提供 `ASC` 语言支持、`acl` 库、`kernel_operator.h`） |
| 依赖 | `cmake >= 3.16`、`g++`、`python3` + `numpy` |
| 环境变量 | 已设置 `ASCEND_HOME_PATH`，且能 `source ${ASCEND_HOME_PATH}/set_env.sh` |

## 4 编译与运行

```bash
# 一键：编译 + 生成数据 + 运行 + 精度校验
bash build.sh

# 只编译
bash build.sh --build-only

# 复用已有编译产物，只重跑
bash build.sh --skip-build
```

脚本内部依次执行：

1. `source ${ASCEND_HOME_PATH}/set_env.sh`
2. `cmake -S . -B build && cmake --build build`
3. `python3 scripts/gen_data.py`（在 `build/` 下生成 `input/` 与 `output/golden_*.bin`）
4. 运行 `build/add_custom`，再执行 `python3 scripts/verify_result.py`

预期输出末尾为：

```
====================================================
AddCustom 精度校验（rtol=1e-3, atol=1e-4）
====================================================
Shape 1_1_1_128: PASSED (elements=128, max diff=0.000000)
Shape 1_4_32_64: PASSED (elements=8192, max diff=0.000000)
Shape 8_16_32_32: PASSED (elements=131072, max diff=0.000000)
====================================================
Total 3, Passed 3, Failed 0
=== 全部通过 ===
```

## 5 实现要点

- **多核切分**：先按 `TILE_LENGTH=8192` 元素分块，再把块数均分到 `blockNum` 个 AI Core；尾核处理剩余元素 `tailNumLastCore`，避免越界。
- **Double Buffer**：`x`、`y`、`z` 各开 2 份 UB 缓冲，MTE2 搬运与 Vector 计算流水重叠。
- **尾块处理**：最后一块可能不足 `TILE_LENGTH`，用 `DataCopyPad` 按实际字节数搬运，支持非 32B 对齐。
- **Tiling 一致性**：`AddTilingData` 的字段顺序与类型在 Host、Kernel 共用同一个头文件，保证两端布局一致。
- **计算 API**：`AscendC::Add(zLocal, xLocal, yLocal, count)` 逐元素相加。

## 6 验证口径说明

- golden 用 `float32` 累加后转回 `float16`，覆盖 fp16 舍入差异，容差取 `rtol=1e-3 / atol=1e-4`。
- 输入含正负混合、零值以及 fp16 边界值 `65504`，用于覆盖进位与符号相反的情况。
