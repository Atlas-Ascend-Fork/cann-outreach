# add_custom 算子

## 1. 算子功能

`add_custom` 是一个基于 Ascend C 编程语言实现的自定义算子，对两个输入张量执行逐元素加法：

```
z = x + y
```

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom` |
| 输入 | `x`、`y`，均为 float16、ND 格式、二维张量 `[N2, N1]` |
| 输出 | `z`，float16、ND 格式，shape 与输入一致 `[N2, N1]` |
| 数学公式 | `z[i, j] = x[i, j] + y[i, j]` |
| 计算位置 | AI Core（AIV），矢量计算单元 |

实现要点：

- Host 侧（`op_host/`）完成算子原型注册、Shape/DataType 推导以及 Tiling 参数计算。
- Kernel 侧（`op_kernel/`）使用 `TQue` 双缓冲（`BUFFER_NUM = 2`）组织 CopyIn / Compute / CopyOut 三级流水，调用 `AscendC::Add` 完成 float16 矢量加法。
- Tiling 参数：`BLOCK_DIM = 8`、`TILE_NUM = 8`，按元素总数均分到各 AI Core，再在核内分块处理。

**约束**：当前实现按整除方式切分数据，要求 `N2 * N1` 能被 `BLOCK_DIM * TILE_NUM * BUFFER_NUM = 128` 整除（例如 `[4, 256]`、`[8, 512]`）。`scripts/gen_data.py` 会自动检查该条件。

## 2. 适用环境

- 硬件：搭载 Ascend 910B 系列 AI 处理器的设备（如 Atlas 800/900 训练或推理产品）。
- 软件：CANN Toolkit（建议 8.0 及以上版本，需提供 `ASC` CMake 模块与 `npu_op_*` 系列构建函数）。
- 编译环境：Linux（Ubuntu 18.04+ / EulerOS 2.0+）、CMake 3.19.0 及以上、GCC、Bash、Python 3.8+。
- 验证依赖：Python 包 `numpy`（仅用于生成与比对数据，不参与算子编译）。
- 目标芯片系列：默认 `ascend910b`，与 `op_host/add_custom.cpp` 中 `AddConfig("ascend910b")` 一致。若目标设备不同，请同时修改 `CMakeLists.txt` 的 `ASCEND_SOC_SERIES` 与 Host 侧 `AddConfig`。

## 3. 工程结构

```
add_custom/                     # 工程根目录（本目录）
├── op_host/
│   ├── add_custom.cpp          # 算子原型注册、InferShape/InferDataType、TilingFunc
│   └── add_custom_tiling.h     # Host/Kernel 共享的 TilingData 结构
├── op_kernel/
│   └── add_custom.cpp          # Ascend C Kernel 实现与核函数入口
├── scripts/
│   ├── gen_data.py             # 生成 x/y 输入与 golden 数据
│   └── verify.py               # 比对算子输出与 golden 数据
├── build.sh                    # 构建入口脚本
├── CMakeLists.txt              # 构建配置
└── README.md                   # 本文档
```

## 4. 编译命令

在具备上述环境的 Linux 终端中执行：

```bash
cd <工程根目录>

# 首次使用请赋予执行权限
chmod +x build.sh

# 如当前终端尚未加载 CANN 环境，可先执行（路径按实际安装位置调整）
source /usr/local/Ascend/cann/set_env.sh

# 编译并打包
./build.sh
```

也可通过环境变量或 CMake 参数指定目标芯片与算子包 vendor：

```bash
ASCEND_SOC_SERIES=ascend910b ./build.sh
# 或
cmake -S . -B build -DASCEND_SOC_SERIES=ascend910b -Dvendor_name=customize
cmake --build build --target binary package --parallel 8
```

构建成功后，会在 `build/` 目录下生成自定义算子安装包 `custom_opp_*.run`。安装（部署）算子包：

```bash
./build/custom_opp_*.run
```

> 说明：交付内容仅包含源码与脚本，不包含 `build/`、`build_out/` 等编译产物。

## 5. 验证方法

### 5.1 生成测试数据

```bash
python3 scripts/gen_data.py --n2 4 --n1 256 --output-dir ./data --seed 2026
```

该命令在 `./data/` 下生成 `x.bin`、`y.bin` 和 `golden.bin`，均为 float16、ND 布局、shape `[4, 256]`。

### 5.2 调用算子并保存输出

安装算子包后，通过生成的 aclnn 单算子接口（如 `aclnnAddCustom`）在应用程序中读取 `x.bin`、`y.bin`，调用算子并将输出 `z` 按 ND 顺序保存为二进制文件（例如 `./data/z.bin`）。数据类型为 float16，元素个数为 `N2 * N1`。

### 5.3 比对结果

```bash
python3 scripts/verify.py \
    --result ./data/z.bin \
    --golden ./data/golden.bin \
    --n2 4 --n1 256
```

默认使用严格比对（`rtol=0, atol=0`）；如硬件存在舍入差异，可放宽容差：

```bash
python3 scripts/verify.py --result ./data/z.bin --golden ./data/golden.bin \
    --n2 4 --n1 256 --rtol 0.001 --atol 0.001
```

输出包含最大绝对误差与不一致元素个数；全部通过时打印 `VERIFY PASS` 并以退出码 0 结束，否则打印 `VERIFY FAIL` 并以退出码 1 结束。

## 6. 注意事项

- 输入 `x`、`y` 的 shape 必须完全一致且为二维，数据类型必须为 float16，数据格式必须为 ND；不满足条件时 Shape/DataType 推导会返回失败。
- Kernel 使用 `GetBlockNum()` / `GetBlockIdx()` 进行多核切分，实际启动核数由 Tiling 阶段通过 `SetBlockDim` 设置。
- 修改 `BLOCK_DIM` 或 `TILE_NUM` 时，请同步更新 `scripts/gen_data.py` 中的对齐常量。
