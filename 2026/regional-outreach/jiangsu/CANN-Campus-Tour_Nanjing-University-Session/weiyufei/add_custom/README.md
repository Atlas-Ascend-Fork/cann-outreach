# add_custom 算子（Ascend C）

对两个二维 `float16`、`ND` 输入张量执行逐元素加法：

```text
z = x + y
x, y, z : [N2, N1], dtype = float16, format = ND
```

| 项目 | 说明 |
|------|------|
| 算子名称 | `add_custom`（计算核函数名）/ `AddCustom`（算子类型名，OpDef 注册名，CANN 惯例 PascalCase） |
| 数学公式 | `z = x + y`（逐元素） |
| shape | 2 维，如 `[N2, N1]`；x 与 y 必须同形 |
| 数据类型 | `float16`（Ascend C 中为 `half`） |
| 数据格式 | `ND` |
| 目标平台 | Ascend AI Core（默认 `ascend910b`，可换 `ascend910` / `ascend310p` 等） |
| 开发框架 | Ascend C（CANN 8.x 自定义算子工程） |

## 工程结构

```text
add_custom/
├── build.sh                    # 构建入口脚本
├── CMakeLists.txt              # 顶层构建配置
├── README.md                   # 本文档
├── op_host/
│   ├── CMakeLists.txt          # Host 侧构建配置
│   ├── add_custom.cpp          # 算子注册 + shape/dtype 推导 + tiling 实现
│   └── add_custom_tiling.h     # Host / Kernel 共享的 tiling 参数定义
├── op_kernel/
│   ├── CMakeLists.txt          # Kernel 侧构建配置（opc 编译）
│   └── add_custom.cpp          # Ascend C 核函数实现
└── scripts/
    └── verify_add_custom.py   # 精度验证脚本（NPU 运行 + CPU 参考比对）
```

## 实现要点

### Kernel（`op_kernel/add_custom.cpp`）

- **核间并行**：每个 AI Core 按 `blockLength` 领取数据段，段起点 32 字节对齐。
- **核内并行**：每段再按 `tileLength` 分块，双缓冲（`BUFFER_NUM=2`）流水。
- **三阶段流水**：`CopyIn`（GM→UB）→ `Compute`（`Add` 向量加法）→ `CopyOut`（UB→GM）。
- **尾块安全**：`DataCopyPad` 处理不足 32 字节的最后一块，支持任意 `totalLength`
  （包括非 16 元素整数倍、单元素、零元素张量）。
- ND 格式 2 维数据在 GM 中连续存放，等价于 `N2*N1` 个元素的 flat 向量，
  故直接按总元素数切分，无需单独处理行列。

### Tiling（`op_host/add_custom_tiling.h` + `op_host/add_custom.cpp`）

- `totalLength = N2 * N1`；`blockLength` 向上对齐到 32 字节边界；
  `tileLength = min(blockLength, 8192)`。
- 核数按平台实际 AI Core 数（`PlatformAscendC::GetCoreNumAiv`）与数据量取小。
- Host 端 `SaveToBuffer` 序列化，Kernel 端 `GET_TILING_DATA` 反序列化读取。

### 算子注册（`op_host/add_custom.cpp`）

- 输入 x / y、输出 z：`float16` + `ND`。
- `InferShape`：输出 z 的 shape = 输入 x 的 shape；`InferDataType`：输出为 `float16`。
- shape 校验：仅接受两个维度完全相同的 2 维张量，否则返回 `GRAPH_FAILED`。
- `AICore().AddConfig("ascend910b")`：**换平台时请同步修改**（并同步 `build.sh --soc`）。

## 适用环境

| 依赖 | 要求 |
|------|------|
| 操作系统 | Linux（x86_64 / aarch64），或 WSL |
| CANN Toolkit | 8.x 开发环境（含 `opc` 编译器、`msopgen` 可选） |
| 硬件 | Ascend AI Core（如 Atlas 800/300I、Ascend 910B 等），验证时需 NPU 可访问 |
| 构建工具 | CMake ≥ 3.16、make、bash |
| 验证依赖 | python3 + numpy；可选 torch + torch_npu（脚本会自动探测） |

> 无 CANN 环境时，`build.sh` 自动降级为源文件语法检查（不产出二进制），
> 便于在纯代码环境先行校验工程完整性。

## 编译命令

```bash
# 1) 设置 CANN 环境变量（按实际安装路径修改）
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 2) 进入工程根目录并编译（默认 ascend910b）
cd add_custom
bash build.sh

# 其他常用形式:
bash build.sh --soc ascend310p          # 指定目标 SoC
bash build.sh --cann /path/to/cann     # 指定 CANN 安装路径
bash build.sh --jobs 8                 # 指定编译并行度
bash build.sh clean                    # 清理构建目录
```

构建产物（需 CANN 开发环境）：

```text
build/op_host/libadd_custom_host.so          # Host 侧算子注册 / tiling 库
build/op_kernel/kimpl/<soc>/add_custom.o     # AI Core 算子二进制
```

## 验证方法

### 1. 精度验证（推荐）

```bash
# 确保自定义算子已安装且环境变量已生效（见下方"安装"）
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 scripts/verify_add_custom.py                 # 跑内置用例集
python3 scripts/verify_add_custom.py --shape 8 32   # 只测单个 shape
python3 scripts/verify_add_custom.py --seed 7        # 换随机种子
```

脚本在 NPU 上运行 `AddCustom`，与 numpy 参考结果逐元素比对
（`rtol=1e-2, atol=1e-2`，适配 fp16 舍入）。内置用例覆盖整块、非对齐尾块、
单元素、较大规模等场景。全部通过输出 `RESULT: PASS`（退出码 0），
否则 `RESULT: FAIL`（退出码 1）。

若算子未安装或无 NPU，脚本自动降级为 CPU 参考自检并给出提示。

### 2. 安装自定义算子（验证前置）

```bash
# 方式 A: 安装到 CANN OPP 目录（需 ASCEND_OPP_PATH 已设置）
export ASCEND_CUSTOM_OPP_PATH=/path/to/install/customize
cp -r build/op_host/libadd_custom_host.so ${ASCEND_CUSTOM_OPP_PATH}/op_api/lib/

# 方式 B: 直接指定环境变量（无需拷贝）
export ASCEND_CUSTOM_OPP_PATH=${PWD}/build/op_host
export LD_LIBRARY_PATH=${ASCEND_CUSTOM_OPP_PATH}:${LD_LIBRARY_PATH}
```

> 完整打包为 `custom_opp_<os>_<arch>.run` 安装包需借助 `msopgen` 生成的工程
> 脚手架（`cmake/`、`framework/` 等），不在本自包含工程范围内；
> 本工程的 `build.sh` 产出的是可直接加载的库与算子二进制，适合开发调试。

## 注意事项

1. **型号**：`op_host/add_custom.cpp` 中 `AICore().AddConfig("ascend910b")`
   与 `build.sh --soc` 必须与目标硬件一致（910B / 910 / 310P3 / Kirin 等）。
2. **命名**：计算核函数名为 `add_custom`，算子类型名为 `AddCustom`。
   如需类型名严格为 `add_custom`，将 `op_host/add_custom.cpp` 中的类名、
   `OP_ADD(…)` 实参与 `REGISTER_TILING_DATA_CLASS` 首参统一改为 `add_custom` 即可。
3. **队列位置枚举**：CANN 8.x 使用 `AscendC::TPosition::VECIN / VECOUT`；
   个别 CANN 9.x 版本写作 `QuePosition::VECIN / VECOUT`，若编译报未定义请按版本替换。
4. **workspace**：本算子不使用额外 workspace（tiling 中已置 0）。