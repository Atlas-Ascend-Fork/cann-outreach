# add_custom 自定义算子（Ascend C）

## 1. 算子功能

`add_custom` 是一个使用 **Ascend C** 语言实现的逐元素加法算子，接收两个 2 维 float16 ND
输入张量 `x` 与 `y`，执行逐元素加法，返回结果张量 `z`：

```
z = x + y
```

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom` |
| 数学公式 | `z = x + y`（逐元素加法） |
| 输入 | `x`、`y` |
| 输出 | `z` |
| Shape | 2 维，如 `[N2, N1]`（`x`、`y`、`z` 同形） |
| 数据类型 | float16 |
| 数据格式 | ND |
| 实现语言 | Ascend C（CANN AI Core） |

## 2. 适用环境

- **CANN 版本**：CANN 8.x（Ascend C 自定义算子开发模式）。
- **硬件**：Ascend NPU（Atlas 系列 / Ascend 910 / 310P 系列，AI Core）。
- **操作系统**：Linux（CANN 工具包与 NPU 驱动要求 Linux 环境）。
- **工具链**：CANN 自带 `ccec` AI Core 编译器，`cmake`（≥ 3.13），`bash`。
- **验证环境**：Python3 + `numpy`。

> 本工程为完整算子工程文件；编译与验证前请先按上述要求准备环境。

## 3. 目录结构

```
add_custom/
├── op_host/                     # Host 侧
│   ├── add_custom.cpp           #   算子注册（OpDef）与 TilingFunc 实现
│   └── add_custom_tiling.h      #   Tiling 数据结构（host / kernel 共用）
├── op_kernel/                   # Kernel 侧（AI Core）
│   └── add_custom.cpp           #   Ascend C kernel 实现（z = x + y）
├── scripts/                     # 辅助脚本与验证脚本
│   ├── gen_data.py              #   测试数据与标杆结果生成
│   └── verify_result.py         #   算子输出与标杆结果对比
├── build.sh                     # 构建入口
├── CMakeLists.txt               # 顶层构建配置
└── README.md                    # 本文档
```

## 4. 编译

```bash
# 1) source CANN 环境（路径按实际 CANN 安装位置调整）
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 2) 构建
./build.sh
```

`build.sh` 内部执行 `cmake -S . -B build` + `cmake --build build`，成功后产物位于
`build/` 目录：

- `build/libadd_custom_host.so` —— Host 侧动态库（算子注册与 tiling）。
- `build/add_custom.o` —— AI Core kernel 目标文件（由 `ccec` 编译 op_kernel 生成）。

> 若环境中未找到 `ccec`，CMake 会跳过 Kernel 侧编译并给出警告；
> 此时 Host 侧仍可正常构建，Kernel 可按对应 CANN 版本文档手动编译，
> 或使用 `ASCENDC_CPU_DEBUG` CPU 调试模式运行。

## 5. 验证方法

### 5.1 生成测试数据

```bash
cd <工作目录>
python3 scripts/gen_data.py            # 默认 shape = (8, 2048)
python3 scripts/gen_data.py 16 128     # 自定义 2 维 shape [N2, N1]
```

生成 `x.bin`、`y.bin`（float16 随机输入）与 `golden.bin`（CPU 标杆结果 `x + y`）。

> 注意：当前实现按 `totalLength` 均分为 `tileNum = 8` 块处理，
> 请使用元素总数可被 8 整除的 shape（如 `[8, 2048]`、`[16, 128]`）。

### 5.2 对比算子输出

将 NPU 上运行的 `add_custom` 输出保存为 `z.bin` 后：

```bash
python3 scripts/verify_result.py z.bin golden.bin
```

脚本逐元素比较 `z.bin` 与 `golden.bin`，输出最大绝对误差并在容差内打印
`PASS`，否则打印 `FAIL` 并以非零码退出。

## 6. Tiling 说明

- Host 侧 `TilingFunc` 读取输入 shape，计算元素总数 `totalLength`，
  连同 `tileNum = 8` 写入 tiling 数据（`op_host/add_custom_tiling.h` 中
  `optiling::TilingData`），`blockDim = 1`（单核）。
- Kernel 侧通过 `GET_TILING_DATA` 读取参数，将数据分为 `tileNum` 块，
  使用**双缓冲**（每队列 2 块）流水执行 `CopyIn → Compute → CopyOut`，
  向量加法使用 Ascend C 内建 `Add` 指令完成。

## 7. 注意事项

- 算子仅支持 float16、2 维、ND；请确保 `x`、`y` 同形。
- 算子已在 Host 侧注册适配 `ascend910b` / `ascend910` / `ascend310p`，
  如需其他型号请在 `op_host/add_custom.cpp` 中增删 `AddConfig`。
- 工程内不含任何 Git 元数据、编译产物与缓存；构建生成的 `build/` 目录
  与测试输出文件可按需删除。
