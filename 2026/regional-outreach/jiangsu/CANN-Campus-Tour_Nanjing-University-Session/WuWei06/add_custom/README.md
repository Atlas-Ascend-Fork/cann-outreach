# add_custom 自定义算子

基于 Ascend C 开发的逐元素加法算子，对两个输入张量 `x`、`y` 执行逐元素加法，输出结果张量 `z`。

- **数学公式**: `z = x + y`
- **输入**: `x`, `y`（张量）
- **输出**: `z`（张量）
- **Shape**: 2 维，如 `[N2, N1]`（行主序 ND 布局，按展平总量分核处理）
- **数据类型**: `float16`
- **数据格式**: `ND`

## 目录结构

```
add_custom/
├── CMakeLists.txt          # 顶层构建配置
├── README.md
├── build.sh                # 构建入口
├── op_host/                # Host 侧实现与 tiling 文件
│   ├── CMakeLists.txt
│   ├── add_custom.cpp      # 算子原型注册 + shape/dtype 推导 + tiling 策略
│   └── add_custom_tiling.h # host/kernel 共用的 tiling 数据结构
├── op_kernel/              # Kernel 侧实现
│   ├── CMakeLists.txt
│   └── add_custom.cpp      # 核函数: TQue 双缓冲流水线, 向量化 Add
└── scripts/                # 辅助脚本与测试验证脚本
    ├── run_test.sh         # 一键构建 + 单元测试
    └── test_add_custom.py  # tiling 分核逻辑 + golden 数学校验
```

## 实现要点

| 侧 | 文件 | 说明 |
| :--- | :--- | :--- |
| host | `op_host/add_custom.cpp` | `OpDef` 注册（输入 x/y、输出 z，均 DT_FLOAT16 / FORMAT_ND，AddConfig `ascend910b`）；`InferShape`/`InferDataType` 推导 z 与 x 一致；`TilingFunc` 将展平总元素数写入 tiling 数据并设置 8 核并行 |
| kernel | `op_kernel/add_custom.cpp` | 8 核均分展平数据（尾核兜底余量），每核内按 128 元素/片流水搬运，`TQue` 双缓冲实现 `CopyIn -> Compute -> CopyOut` 三级流水，`Add` 向量指令整片计算，`DataCopyPad` 处理尾块 |

## 适用环境

- **操作系统**: Linux（x86_64 或 aarch64）
- **CANN 版本**: CANN 8.x（Ascend C 自定义算子工程，`msopgen` FrameworkLaunch 风格）
- **AI 处理器**: 昇腾 910B 系列（`ascend910b`），可通过 `SOC_VERSION` 参数适配其他型号
- **依赖**: CANN 工具包（ascend-toolkit）、CMake >= 3.16、Python 3（运行单元测试需 `numpy`）

## 编译命令

```bash
cd add_custom

# 默认: Ascend910B1, CANN 路径取环境变量 ASCEND_CANN_PACKAGE_PATH
# 或 /usr/local/Ascend/ascend-toolkit/latest
bash build.sh

# 指定 SoC 型号与 CANN 路径
bash build.sh Ascend910B3 /path/to/ascend-toolkit/latest
```

构建产物位于 `build_out/`：

| 产物 | 用途 |
| :--- | :--- |
| `libcust_opsproto_rt2.0.so` | 算子原型注册库（构图/算子定义） |
| `libcust_opmaster_rt2.0.so` | tiling 库（tiling 函数实现） |
| `libadd_custom_kernels.so` | 核函数库（kernel 实现） |

## 验证方法

### 1. 一键构建 + 单元测试（推荐）

```bash
bash scripts/run_test.sh
```

脚本先执行 `build.sh` 编译工程，再运行 `scripts/test_add_custom.py`，覆盖：

- **tiling 分核逻辑**: 与 `op_host`（`BLOCK_DIM=8`）/`op_kernel`（`TILE_LENGTH=128`）实现镜像，校验 8 核分片不重叠、无遗漏、尾核兜底正确，以及每核内 128 元素/片的分片覆盖完整；
- **golden 数学校验**: 生成 float16 精确可表示的随机数据，验证 `z == x + y` 无舍入误差，并校验 ND 2 维行主序展平布局与 kernel 一维分片一致、二进制落盘/回读一致。

也可单独运行单元测试（pytest 可直接收集）：

```bash
python3 scripts/test_add_custom.py
# 或
python3 -m pytest scripts/test_add_custom.py -v
```

### 2. 真机端到端验证（可选）

将构建产物安装为自定义算子包后，在昇腾 910B 设备上通过 ACL / ATC 图编译调用 `AddCustom` 算子（输入 x、y 为 float16 ND 张量，如 `[8, 2048]`），比对输出 `z` 与 CPU 计算结果（`x + y`）一致即验证通过。
