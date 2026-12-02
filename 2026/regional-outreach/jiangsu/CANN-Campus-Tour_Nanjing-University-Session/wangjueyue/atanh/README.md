# atanh 算子工程（AscendC）

## 1. 算子功能

`atanh` 是基于 AscendC 框架开发的逐元素反双曲正切算子：

```
y = atanh(x) = 0.5 * ln((1 + x) / (1 - x))
```

| 项 | 说明 |
| --- | --- |
| 算子名称 | `atanh` |
| 输入 | `x`：float16，Shape `[N4, N3, N2, N1]`，Format `ND` |
| 输出 | `y`：float16，Shape 同输入，Format `ND` |
| 计算方式 | 逐元素（element-wise），多核并行 + 核内双缓冲分块 |
| 目标平台 | 昇腾 AI 处理器 `ascend910b` |

Tiling 策略：Host 侧将元素总数 `N4*N3*N2*N1` 下发给 Kernel，Kernel 侧按 8 核并行切分，每核内部再按 `tileNum * BUFFER_NUM`（8 × 2）分块，双缓冲流水执行 CopyIn → Compute（`AscendC::Atanh` 向量指令）→ CopyOut。

## 2. 目录结构

```
atanh/
├── build.sh                  # 构建入口
├── CMakeLists.txt            # 根构建配置
├── README.md
├── op_host/
│   ├── CMakeLists.txt        # op_host 库构建（op_proto / tiling / aclnn API）
│   └── atanh.cpp             # Tiling 函数、InferShape/InferDataType、OpDef 注册
├── op_kernel/
│   ├── CMakeLists.txt        # kernel 编译与打包
│   ├── atanh.cpp             # Kernel 侧实现（双缓冲流水线）
│   └── atanh_tiling.h        # Host/Kernel 共用 TilingData 结构
└── scripts/
    ├── verify_atanh.py       # 离线精度验证脚本（numpy golden 比对）
    └── check_tree.sh         # 交付目录规范自检脚本
```

## 3. 适用环境

- 昇腾 AI 处理器：Ascend 910B 系列（`ascend910b`）
- CANN 套件：8.0.RC1 及以上（AscendC 算子开发工具链，含 `npu_op_library` 等 CMake 模块）
- 操作系统：Linux（aarch64/x86_64 均可）
- 依赖工具：CMake ≥ 3.16、Python 3 + numpy（仅验证脚本需要）

## 4. 编译命令

```bash
# 1. 加载 CANN 环境（按实际安装路径调整）
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 2. 编译（在工程根目录执行）
cd atanh
bash build.sh
```

也可显式指定 CANN 路径：

```bash
ASCEND_HOME_PATH=/path/to/ascend-toolkit/latest bash build.sh
```

编译产物位于 `build_out/`，包括自定义算子包（`.run`）等。如需安装到环境，执行生成包并按提示安装即可。

## 5. 验证方法

题目要求免编译运行交付，以下为部署环境中的标准验证步骤：

1. **算子包安装**：安装 `build_out/` 下生成的算子包后，通过 aclnn 接口
   （`aclnnAtanh`）或 PyTorch NPU 适配方式调用该算子。
2. **生成数据与运行**：构造 float16 输入 `input_x.bin`（Shape `[N4,N3,N2,N1]`），
   调用算子得到输出 `output_y.bin`。
3. **精度比对**（无需 NPU 即可比对）：

   ```bash
   python3 scripts/verify_atanh.py --input input_x.bin --output output_y.bin --shape N4 N3 N2 N1
   ```

   判据：与 numpy `arctanh`（float32 计算后转 float16）逐元素 `rtol=1e-3, atol=1e-3`，
   不匹配元素占比 ≤ 1e-4 输出 `test pass!`。
4. **交付目录自检**：

   ```bash
   bash scripts/check_tree.sh
   ```

   检查根目录六项规范，以及是否误含 Git 元数据、缓存、编译产物、日志和压缩包。

## 6. 说明

- 工程仅含 `op_host/`、`op_kernel/`、`scripts/`、`build.sh`、`CMakeLists.txt`、`README.md` 六项，
  不包含任何 Git 元数据或编译产物。
- `op_kernel/atanh_tiling.h` 为 Host/Kernel 共用的 Tiling 数据结构（标准 C++ 语法定义，
  Host 侧 `GetTilingData` 赋值，Kernel 侧 `REGISTER_TILING_DEFAULT` + `GET_TILING_DATA` 解析）。
- 输入需满足 `|x| < 1`；`|x| >= 1` 时 atanh 在实数域无定义，结果未定义。
