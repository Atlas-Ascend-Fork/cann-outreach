# Atanh 自定义算子（AscendC）

本工程基于昇腾 Ascend C 实现逐元素反双曲正切算子 `Atanh`（核函数名 `atanh`）。工程只需生成完整源码，编译、上板运行与精度测试由使用方在已安装 CANN 的昇腾环境中自行完成。

## 算子功能

计算公式：

```text
y = atanh(x) = 0.5 * ln((1 + x) / (1 - x))
```

| 项 | 说明 |
| --- | --- |
| 算子名称 / OpType | `atanh` / `Atanh` |
| 输入 | `x`，1 个，必选 |
| 输出 | `y`，1 个，与输入同 shape、同 dtype |
| Shape | 4 维 ND，形如 `[N4, N3, N2, N1]`。Host 侧 InferShape 将输出 shape 置为与输入相同；Tiling 按元素总数 `N4*N3*N2*N1` 展平后切分 |
| 数据类型 | `float16` |
| 数据格式 | `ND` |
| 定义域 | 数学定义要求 `x ∈ (-1, 1)`。`|x| = 1` 时结果为 `±inf`，`|x| > 1` 时为 `NaN` |

Kernel 不直接调用官方 HighLevel `AscendC::Atanh`：该接口文档约束输入须落在 `(-0.99, -0.001) ∪ (0.001, 0.99)`，无法覆盖完整定义域。本实现先将 `float16` `Cast` 到 `float32`，再用已文档化的矢量接口 `Adds` / `Muls` / `Div` / `Ln` 计算，最后以 `CAST_RINT` 舍入回 `float16`，避免半精度下 `1±x` 抵消以及接近边界时的溢出问题。

## 适用环境

- 硬件：昇腾 NPU。默认构建目标为 Atlas A2 系列（`ascend910b`）。也在 Host 原型中注册了 `ascend910`、`ascend310p`，可通过 `SOC_SERIES` 切换。
- 软件：CANN / 昇腾社区版 8.x 及以上（需提供 `find_package(ASC)` 所用的 CMake modules，常见路径为 `$ASCEND_HOME_PATH/compiler/tikcpp/ascendc_kernel_cmake` 或 `tools/tikcpp/ascendc_kernel_cmake`）。
- 编译工具：CMake ≥ 3.19、GCC/G++、Make、Python 3。
- 验证脚本依赖：`numpy`（离线验证不需要 NPU）。

使用前请加载 CANN 环境，例如：

```bash
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
# 或：source /usr/local/Ascend/cann/set_env.sh
```

请按本机实际安装路径修改。`AddConfig` / `ASCEND_SOC_SERIES` 须与目标芯片系列一致，不能直接填写 `npu-smi info` 的 Name 字段。

## 工程结构

工程根目录仅包含以下六项：

```text
atanh/
├── op_host/           # Host 侧：原型注册、InferShape、Tiling 实现与 tiling 头文件
├── op_kernel/         # Kernel 侧：核函数实现
├── scripts/           # 辅助脚本与验证脚本（不另建 test/、tests/）
├── build.sh           # 构建入口
├── CMakeLists.txt     # 顶层构建配置
└── README.md
```

`./build.sh` 运行时会在本目录下生成 `build_out/`（编译产物）。该目录由构建产生，不应随源码一并提交。

## 编译命令

在工程根目录执行：

```bash
chmod +x build.sh scripts/*.sh scripts/*.py
./build.sh
```

常用用法：

```bash
./build.sh                  # 默认 SOC=ascend910b，生成 build_out/custom_opp_*.run
./build.sh ascend310p       # 指定构建目标
SOC_SERIES=ascend310p ./build.sh
./build.sh clean            # 删除 build_out/
```

等价的手工命令：

```bash
cmake -S . -B build_out \
  -DASCEND_CANN_PACKAGE_PATH="${ASCEND_HOME_PATH}" \
  -DASCEND_SOC_SERIES=ascend910b
cmake --build build_out --target binary package --parallel 8
```

编译成功后安装算子包：

```bash
./build_out/custom_opp_*.run
```

安装路径一般为 `$ASCEND_OPP_PATH/vendors/customize/`。如需调用 aclnn 接口，请将其中 `op_api/lib` 加入 `LD_LIBRARY_PATH`。

## 验证方法

验证脚本均位于 `scripts/`，不要在工程中新建 `test/` 或 `tests/`。

### 1. 离线验证（无需 NPU / CANN）

在工程根目录：

```bash
python3 -m pip install numpy    # 若尚未安装
./scripts/run_verify.sh
# 或指定带尾块的 4 维 shape：
./scripts/run_verify.sh offline --shape 2,3,5,7
```

该模式会：

- 生成定义域内的 4 维 `float16` 输入；
- 按 Host 侧同样的核间切分与尾块策略遍历数据；
- 用与 Kernel 相同的公式 `0.5 * ln((1+x)/(1-x))`（fp32 计算再转 fp16）得到结果；
- 与 `numpy.arctanh` 比较，相对/绝对误差阈值均为 `1e-3`。

看到 `INFO: you have passed the Precision!` 即表示离线公式与切分逻辑通过。

### 2. 生成输入与 golden

```bash
./scripts/run_verify.sh gen --shape 2,3,5,7 --out-dir ./data
# 等价于：
python3 scripts/gen_data.py --shape 2,3,5,7 --out-dir ./data
```

将写出 `data/input_x.bin`（`float16` 小端）、`data/golden.bin` 与 `data/shape.txt`。默认 shape `2,3,5,7` 元素个数为 210，不能被 8 核和 16 元素对齐整除，用于覆盖尾块。

### 3. 上板后比对

完成编译并安装算子包后，用本机 aclnn / 单算子调用流程读取 `input_x.bin`，将输出写成 `output.bin`（同样为 `float16` 裸数据），再执行：

```bash
./scripts/run_verify.sh compare --output ./data/output.bin --golden ./data/golden.bin
# 等价于：
python3 scripts/verify_result.py --output ./data/output.bin --golden ./data/golden.bin
```

通过时同样打印 `INFO: you have passed the Precision!`。

## Tiling 说明

- 将 4 维 tensor 展平为长度为 `totalLength = N4*N3*N2*N1` 的一维缓冲。
- 最多使用 8 个 AI Core；数据量不足 8 时按元素数收缩核数。
- 不能整除的剩余元素分给前 `formerNum` 个核（每个多 1 个元素）。
- 每核再按 `tileLength`（默认最多 2048，且按 16 个 `float16` / 32B 对齐）切块，最后一块为 `*LastTileLength`。
- Kernel 通过 `DataCopyPad` 搬运非整 32B 的尾块，避免越界读写。

## 参考文档

- 华为昇腾文档中心：Ascend C 自定义算子开发（AddCustom 快速入门、工程编译与部署）
- Ascend C 矢量接口：`Ln`、`Div`、`Adds`、`Muls`、`Cast`、`DataCopyPad`
- 官方 HighLevel `Atanh` 接口说明（定义域受限，本工程未直接调用）
