# add_custom 自定义算子工程（Ascend C）

## 1. 算子功能

`add_custom` 对两个输入张量 `x`、`y` 执行逐元素加法，输出结果张量 `z`：

```
z = x + y
```

| 项目 | 约束 |
| --- | --- |
| 输入 | `x`、`y`：2 维张量，如 `[N2, N1]`，`float16`，`ND` 格式，形状相同 |
| 输出 | `z`：与输入同形状、同类型的 `float16` `ND` 张量 |
| Shape 推导 | 输出 shape 直接取输入 `x` 的 shape |
| 属性 | 无 |

## 2. 工程结构

```
add_custom/
├── build.sh                  # 构建入口脚本
├── CMakeLists.txt             # 工程根构建配置（声明算子包、添加子目录）
├── README.md
├── op_host/                  # Host 侧实现与 Tiling 定义
│   ├── CMakeLists.txt        # Host 侧库编译配置（原型/tiling 代码生成、aclnn 封装）
│   ├── add_custom.cpp        # Tiling 实现、InferShape/InferDataType、算子原型注册
│   └── add_custom_tiling.h   # TilingData 结构定义（Host 与 Kernel 共享）
├── op_kernel/                 # Kernel 侧实现
│   ├── CMakeLists.txt        # 核函数编译配置
│   └── add_custom.cpp        # add_custom 核函数（分块搬运 + 逐元素 Add）
└── scripts/                  # 辅助与验证脚本
    ├── test_add_custom.py    # aclnn 单算子端到端验证（numpy 对照）
    ├── gen_golden.py        # 生成 .txt  golden 数据，供 msame/st 对比
    └── run_verification.sh   # 一键验证入口
```

## 3. 实现要点

- **Tiling（`op_host/add_custom.cpp`）**：计算 `totalLength`（输入元素总数），按
  `SIMD_NUM_BLOCKS(8) × TILE_NUM(8) × BUFFER_NUM(2) × TILE_LENGTH(128) = 16384`
  的固定分块模型组织数据。要求 `totalLength % 16384 == 0`，否则 Tiling 报错
  （调用方需保证数据规模满足该约束，或用 `gen_golden.py --size` 选择合法规模）。
- **核函数（`op_kernel/add_custom.cpp`）**：每个 AI Core 处理 `totalLength / GetBlockNum()`
  个元素，通过 UB 双缓冲做 `MTE2→V→MTE3` 流水，对每个 tile 调用 `AscendC::Add`。
- **原型注册**：`x/y/z` 均为 `REQUIRED`，`DataType({ge::DT_FLOAT16})`、
  `Format({ge::FORMAT_ND})`，`OP_ADD(add_custom)` 注册算子名 `add_custom`。
- **构建方式**：采用 CANN 8.x 的 `npu_op_*` CMake 接口（`find_package(ASC)`），
  由 `npu_op_code_gen` 自动生成 aclnn 单算子调用代码。

## 4. 适用环境

| 依赖 | 要求 |
| --- | --- |
| 硬件 | 昇腾 AI 处理器（缺省构建目标 `ascend910b`，见下方说明） |
| 软件 | CANN 8.0 及以上（toolkit + kernels），已安装 `bisheng-compiler` |
| 工具链 | CMake ≥ 3.19，bash，Python3（含 numpy，仅验证脚本需要） |
| 环境变量 | 已 `source ${ASCEND_TOOLKIT_HOME}/bin/set_env.sh`（提供 `ASCEND_TOOLKIT_HOME`、`ASCEND_OPP_PATH` 等） |

**构建目标说明**：工程缺省以 `ASCEND_SOC_SERIES=ascend910b` 构建。若目标硬件不同，
需同时修改三处并保持一致：

1. `op_host/add_custom.cpp` 中 `this->AICore().AddConfig("ascend910b")`；
2. 构建命令（任选其一）：`./build.sh -S <soc_series>`，或
   `cmake -S . -B build -DASCEND_SOC_SERIES=<soc_series>`；
3. 取值以所安装 CANN 版本的产品形态说明为准（如 `ascend310b`）。

## 5. 编译命令

在工程根目录执行：

```bash
chmod +x build.sh          # 首次
./build.sh                 # 等价于:
# cmake -S . -B build
# cmake --build build --target binary package --parallel 8
```

可选参数：

```bash
./build.sh -S ascend310b   # 指定 AI 处理器系列（缺省 ascend910b）
./build.sh -j 4             # 指定并行编译数（缺省 8）
```

编译成功后产物在 `build/` 目录下，包含 `.run` 算子安装包及
`vendors/customize/` 形态的算子库（`op_api/libcust_opapi.so`、`op_impl/` 核函数 `.o` 与 tiling 库）。

部署与调用环境准备：

```bash
./build/custom_opp_*.run                       # 安装算子包到 CANN 目录
export LD_LIBRARY_PATH=${ASCEND_OPP_PATH}/vendors/customize/op_api/lib:${LD_LIBRARY_PATH}
```

## 6. 验证方法

测试脚本统一放在 `scripts/`，提供两种方式：

### 方式一：aclnn 单算子端到端验证（推荐，需昇腾环境）

```bash
cd scripts
python3 test_add_custom.py            # 缺省规模 [64, 256]（满足 16384 整除约束）
python3 test_add_custom.py --m 128 --n 128 --times 3   # 自定义形状与重复次数
python3 test_add_custom.py --device 0
```

脚本通过 `ctypes` 加载 `libcust_opapi.so` 中的 `aclnnAddCustom` /
`aclnnAddCustomGetWorkspaceSize`，随机生成 `x/y`（float16），在 NPU 上执行
`z = x + y`，并与 numpy 结果逐元素比对，校验 dtype、shape 与误差阈值。

### 方式二：golden 数据生成 + 仿真/真实环境对比

```bash
cd scripts
python3 gen_golden.py --size 64 256 --outdir ./golden     # 生成 x.dat/y.dat/z_golden.dat
./run_verification.sh                                    # 编译 → 部署 → 按提示执行对比
```

`run_verification.sh` 会执行 `build.sh`，安装算子包，然后给出在昇腾环境
（msame / 单算子仿真工具）中用上述 golden 文件做逐元素比对的步骤说明。

> 注意：两种方式均需在装有昇腾硬件或仿真的环境上运行；本工程生成阶段不执行
> 编译与测试。