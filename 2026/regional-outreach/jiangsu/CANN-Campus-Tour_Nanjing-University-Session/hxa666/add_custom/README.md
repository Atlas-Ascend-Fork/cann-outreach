# add_custom 算子

基于 Ascend C 编程语言实现的自定义算子，对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`。

- **数学公式**：`z = x + y`（逐元素相加）
- **输入/输出**：`x`、`y`、`z` 均为张量
- **Shape**：2 维，如 `[N2, N1]`
- **数据类型**：float16
- **数据格式**：ND

## 目录结构

```
add_custom/
├── op_host/
│   ├── add_custom.cpp          # Host 侧实现：算子原型注册 + Tiling 函数
│   └── add_custom_tiling.h     # TilingData 定义（Host/Kernel 共用）
├── op_kernel/
│   └── add_custom.cpp          # Kernel 侧实现：CopyIn -> Add -> CopyOut
├── scripts/
│   ├── gen_data.py             # 测试数据生成脚本（x、y、golden）
│   ├── verify_result.py        # 结果比对脚本（输出 vs golden）
│   └── run_add_custom.sh       # 一键验证脚本（构建 + 生成数据 + 验证）
├── build.sh                    # 构建入口
├── CMakeLists.txt              # 构建配置
└── README.md
```

## 适用环境

- 硬件：昇腾 AI 处理器（如 Ascend 910 系列等支持 Ascend C 的产品）
- 软件：CANN Toolkit（建议 7.0 及以上版本），已配置环境变量
- 操作系统：Linux（x86_64 / aarch64）
- 依赖工具：CMake >= 3.16、Python 3（验证脚本依赖 numpy）

## 算子实现说明

- **Host 侧**（`op_host/add_custom.cpp`）：
  - 注册算子 `add_custom` 的输入 `x`、`y` 和输出 `z`，数据类型 `DT_FLOAT16`，格式 `FORMAT_ND`；
  - Tiling 函数根据输入 shape 计算元素总数 `totalLength`，并选取能整除 `blockLength` 的核内切分次数 `tileNum`（不超过 8），保证 Kernel 侧无边界越界；
  - `AddCustomTilingData` 定义于 `op_host/add_custom_tiling.h`，Host 与 Kernel 两侧共用，保证布局一致。
- **Kernel 侧**（`op_kernel/add_custom.cpp`）：
  - 标准 Ascend C 三段式流水：`CopyIn`（GM -> Local，double buffer，队列深度 2）-> `Compute`（`Add` 向量加法）-> `CopyOut`（Local -> GM）；
  - 入口函数 `add_custom(x, y, z, workspace, tiling)`，通过 `GET_TILING_DATA` 解析 TilingData。

## 编译命令

```bash
# CANN Toolkit 安装在默认路径时
bash build.sh

# CANN Toolkit 安装在自定义路径时
export ASCEND_CANN_PACKAGE_PATH=/path/to/ascend-toolkit/latest
bash build.sh
```

构建产物输出至 `build_out/dist`（Host 侧动态库 + 算子包目录布局）。

## 验证方法

一键执行（构建 + 生成数据 + 验证）：

```bash
bash scripts/run_add_custom.sh 8 16    # 使用 [N2, N1] = [8, 16] 的测试数据
```

分步执行：

```bash
# 1. 生成测试数据（float16，shape [8, 16]）
python3 scripts/gen_data.py --shape 8,16 --out build_out/data

# 2. 在已部署算子的昇腾环境中运行算子，将输出写为 build_out/data/output_z.bin
#    （在 scripts/run_add_custom.sh 的 RUN_CMD 处接入实际运行命令）

# 3. 比对算子输出与期望结果，输出 PASS / FAIL
python3 scripts/verify_result.py \
    --output build_out/data/output_z.bin \
    --golden build_out/data/golden.bin
```

比对容差默认 `atol = 1e-2`、`rtol = 1e-2`（float16 精度），可通过 `--atol` / `--rtol` 调整。
