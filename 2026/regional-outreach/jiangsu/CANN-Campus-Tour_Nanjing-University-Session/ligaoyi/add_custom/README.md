# AddCustom 算子工程

## 1. 算子功能

`add_custom` 是一个基于 Ascend C 的逐元素加法自定义算子。它接收两个形状相同的
二维张量 `x`、`y`，返回逐元素相加的结果张量 `z`：

```text
z = x + y
```

设输入形状为 `[N2, N1]`，则输出形状同样为 `[N2, N1]`，且：

```text
z[i][j] = x[i][j] + y[i][j],  0 <= i < N2, 0 <= j < N1
```

算子按 ND 格式的连续内存实现。Kernel 将二维张量展平为一维连续数据，按 AI Vector
Core 数量切分，再在每个 Core 内按 tile 搬入 UB 计算，因此 `[N2, N1]` 的总元素数不
要求是 32 字节的整数倍。

## 2. 算子规格

| 项目 | 说明 |
| --- | --- |
| 算子名称 / OpType | `AddCustom` |
| Kernel 函数名 | `add_custom` |
| 输入 `x` | `float16`，ND，2 维，形状 `[N2, N1]` |
| 输入 `y` | `float16`，ND，2 维，形状与 `x` 相同 |
| 输出 `z` | `float16`，ND，2 维，形状 `[N2, N1]` |
| 数学公式 | `z = x + y` |
| 输入约束 | `x`、`y` 必须同形状；当前实现按连续 ND 存储访问 |
| 输出约束 | 形状、数据类型与输入一致 |
| Tiling 参数 | `totalLength`、`tileLength` |

## 3. 工程目录

工程根目录严格只包含以下六项：

```text
add_custom/
├── op_host/
│   ├── add_custom.cpp          # Host 侧：Tiling、InferShape、InferDataType、OpDef
│   └── add_custom_tiling.h     # TilingData 结构体定义
├── op_kernel/
│   └── add_custom.cpp          # Kernel 侧：按 Core/tile 完成逐元素加法
├── scripts/
│   ├── gen_data.py             # 生成 float16 测试数据及 CPU 参考结果
│   └── verify_add_custom.py    # 校验算子输出与 z = x + y 是否一致
├── build.sh                    # 构建入口
├── CMakeLists.txt              # CANN Ascend C CMake 构建配置
└── README.md                   # 本文件
```

工程不包含 `test/`、`tests/`、`.git/`、Git 元数据、编译产物、缓存、日志或压缩包。
运行 `build.sh` 后生成的 `build/` 目录仅存在于本地，不属于交付内容。

## 4. 适用环境

- **操作系统**：Linux x86_64 或 aarch64。Ascend C 自定义算子构建依赖 Linux 工具链。
- **CANN**：CANN 8.3.RC1 及以上。工程使用 CANN 的 `ASC` CMake 包、
  `npu_op_code_gen`、`npu_op_kernel_sources` 等接口。
- **Python**：Python 3.7 及以上；测试脚本依赖 `numpy`。
- **昇腾硬件**（在 `op_host/add_custom.cpp` 中注册）：
  - Atlas A2 训练/推理系列（`ascend910b`）
  - Atlas 300I Pro / Duo（`ascend310p`）
  - Atlas 200I / 500 A2（`ascend310b`）
- **CMake**：3.16.0 及以上。
- **编译器**：与所安装 CANN 配套的 GCC 及 Ascend C 编译器；无需单独安装其他框架。

默认构建目标为 `ascend910b`。如使用其他产品，请通过 `ASCEND_COMPUTE_UNIT` 指定对应
的 compute unit。

## 5. 编译命令

### 5.1 配置 CANN 环境

假设 CANN 安装在 `/usr/local/Ascend/ascend-toolkit/latest`：

```bash
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
source ${ASCEND_HOME_PATH}/bin/setenv.bash

# 可选：指定目标产品，默认 ascend910b
export ASCEND_COMPUTE_UNIT=ascend910b
```

如果 CANN 安装在自定义路径，只需把 `ASCEND_HOME_PATH` 改为实际路径。构建脚本也接受
`ASCEND_INSTALL_PATH` 作为兼容的回退变量。

### 5.2 一键构建

在工程根目录执行：

```bash
bash build.sh
```

脚本会完成以下动作：

1. 检查 CANN 安装和 `${ASCEND_HOME_PATH}/compiler/tikcpp/ascendc_kernel_cmake`；
2. 执行 CMake 配置，指定 `ASCEND_COMPUTE_UNIT` 和 `CMAKE_PREFIX_PATH`；
3. 构建 `binary` 目标，编译 Kernel；
4. 构建 `package` 目标，生成可安装的自定义算子包。

构建成功后，安装包位于 `build/` 下，文件名形如：

```text
build/custom_opp_<os>_<arch>.run
```

脚本最后会打印实际生成的 `.run` 文件路径。清理构建目录：

```bash
bash build.sh clean
```

### 5.3 手动执行 CMake（可选）

如果不使用 `build.sh`，等价的核心命令为：

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DASCEND_COMPUTE_UNIT=ascend910b \
  -DCMAKE_PREFIX_PATH=${ASCEND_HOME_PATH}/compiler/tikcpp/ascendc_kernel_cmake
cmake --build build --target binary -j 8
cmake --build build --target package -j 8
```

### 5.4 安装算子包（可选）

```bash
cd build
./custom_opp_*.run
```

安装后，算子会注册到 `ASCEND_OPP_PATH` 指向的 `vendors/customize` 目录。实际安装参数
以生成的 `.run` 包提示为准。

## 6. 验证方法

本工程提供两个仅依赖 `numpy` 的脚本。它们不负责启动 NPU，只负责生成数据和比对
算子真实输出，便于在 ACLNN 调用程序、测试框架或已有推理流程中复用。

### 6.1 生成测试数据

```bash
python3 scripts/gen_data.py --shape 37 93 --out-dir ./test_data --seed 2026
```

输出：

```text
test_data/
├── x.bin       # 输入 x，raw little-endian float16
├── y.bin       # 输入 y，raw little-endian float16
├── z_ref.bin   # CPU 参考结果 (x + y)
└── meta.json   # shape、dtype、元素数等元数据
```

`37 x 93 = 3441` 个元素不是 32 字节（16 个 float16）的整数倍，可用于覆盖尾块和
非对齐搬运路径。也可以使用 `--shape 32 64` 等任意二维形状。

### 6.2 运行算子并保存输出

通过 ACLNN、GE 或已有测试框架调用 `AddCustom`，将输出张量 `z` 以 raw float16
二进制写入 `./test_data/z.bin`。输入和输出都按行优先连续排列，shape 为 `[37, 93]`。

### 6.3 比对结果

```bash
python3 scripts/verify_add_custom.py \
  --x ./test_data/x.bin \
  --y ./test_data/y.bin \
  --z ./test_data/z.bin \
  --shape 37 93
```

脚本按“float32 相加后一次舍入到 float16”的方式生成参考值，并输出：

- 是否逐元素完全相等；
- 超出容差的元素数量；
- 最大绝对误差。

通过时输出 `[PASS]`，失败时输出 `[FAIL]` 并以非零码退出。默认容差为
`rtol=1e-3, atol=1e-3`，可通过 `--rtol`、`--atol` 调整。

## 7. 实现说明

### 7.1 Host 侧

`op_host/add_custom.cpp` 中：

- `TilingFunc` 校验输入为 2 维且形状一致，读取 `x` 的存储形状总元素数；
- 根据平台 AIV Core 数量和数据量设置 `blockDim`，避免小张量被过度切分；
- 将 `totalLength` 和固定 tile 长度写入 `AddCustomTilingData`；
- `InferShape` 将输出形状设置为输入 `x` 的形状；
- `InferDataType` 将输出类型设置为输入 `x` 的类型；
- `OpDef` 声明 `x`、`y`、`z` 的名字、必选属性、`float16` 类型和 ND 格式，并注册
  `AddCustom` 的 Tiling 与目标产品配置。

### 7.2 Kernel 侧

`op_kernel/add_custom.cpp` 中：

- 每个 Core 按 32 字节对齐的步长获取一段连续数据，最后一个 Core 可能更短；
- 每个 tile 使用 `DataCopyPad` 从 GM 搬入 UB，从而支持非 32 字节对齐的尾块；
- 调用 `AscendC::Add` 完成逐元素加法；
- 使用 `DataCopyPad` 将结果写回 GM；
- 使用双缓冲队列（`BUFFER_NUM = 2`）组织 VECIN/VECOUT；
- tile 长度为 4096 个 float16 元素，三个张量双缓冲共占用约 48 KiB UB，适用于当前
  注册的 SoC。

### 7.3 边界与限制

- 仅支持 2 维、同形状、连续 ND 的 `float16` 张量；
- 不处理广播；`x`、`y` 形状必须完全一致；
- 空张量（总元素数为 0）会正常返回空输出，Kernel 不执行搬运；
- 若数据量超过 `uint32_t` 可表示的元素数，Tiling 会拒绝该输入；
- 该实现以正确性为主，未针对超大 shape 做更细粒度的多核负载均衡或流水优化。

## 8. 相关文件

- Host 与 Tiling：[op_host/add_custom.cpp](op_host/add_custom.cpp)、[op_host/add_custom_tiling.h](op_host/add_custom_tiling.h)
- Kernel：[op_kernel/add_custom.cpp](op_kernel/add_custom.cpp)
- 数据生成：[scripts/gen_data.py](scripts/gen_data.py)
- 结果校验：[scripts/verify_add_custom.py](scripts/verify_add_custom.py)
- 构建入口：[build.sh](build.sh)、[CMakeLists.txt](CMakeLists.txt)
