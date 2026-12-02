# add_custom 算子（Ascend C）

`add_custom` 是一个使用 Ascend C 编程语言实现的自定义算子，对两个输入张量 `x`、`y` 执行逐元素加法并返回结果张量 `z`，数学公式为：

```
z = x + y
```

## 1. 算子说明

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom`（算子类型 `AddCustom`） |
| 功能 | 逐元素加法 `z = x + y` |
| 输入 | `x`、`y`：2 维张量，Shape 形状为 `[N2, N1]`（任意 2D 形状、任意总元素个数） |
| 输出 | `z`：与 `x` 形状、数据类型一致 |
| 数据类型 | float16（`DT_FLOAT16` / `half`） |
| 数据格式 | ND |
| 计算单元 | Vector 单元（AIV），多个 AI Core 并行切分数据计算 |

算子类型 `AddCustom` 与核函数入口函数名 `add_custom` 遵循 CANN 命名转换规则（大驼峰转小写下划线）。

## 2. 工程目录结构

```
add_custom/
├── CMakeLists.txt            # 顶层构建配置（find_package(ASC) + npu_op_* 接口）
├── build.sh                  # 构建入口脚本
├── README.md                 # 本文档
├── op_host/                  # Host 侧实现
│   ├── CMakeLists.txt        # Host 侧构建配置（aclnn 调用库 / 入图原型库 / Tiling 库）
│   ├── add_custom.cpp        # 算子原型注册、Shape 推导、Tiling 实现
│   └── add_custom_tiling.h   # Tiling 数据结构定义（Host / Kernel 共享）
├── op_kernel/                # Kernel 侧实现
│   ├── CMakeLists.txt        # Kernel 侧构建配置
│   └── add_custom.cpp        # Ascend C 核函数实现
└── scripts/                  # 辅助脚本及测试 / 验证脚本
    ├── check_env.sh          # CANN 环境与硬件检查
    ├── run_test.sh           # 验证入口（环境准备 + 运行验证脚本）
    └── test_add_custom.py    # aclnn 单算子 API 功能验证脚本
```

## 3. 适用环境

| 项目 | 要求 |
| --- | --- |
| 硬件 | 昇腾 Atlas A2 训练 / 推理系列产品（Ascend 910B）；其他系列请通过 `ASCEND_SOC_SERIES` 与 `AddConfig` 同步修改构建目标 |
| CANN 软件 | CANN 8.0.RC2 及以上（支持「工程化算子开发」`npu_op_*` CMake 接口） |
| 操作系统 | Linux（x86_64 / aarch64，与 CANN 软件包一致） |
| 驱动 / 固件 | 已正确安装（`npu-smi info` 可查询到设备） |
| 其他工具 | cmake 3.16+（构建）；python3 + numpy（验证） |

## 4. 编译

### 4.1 环境检查（可选）

```bash
bash scripts/check_env.sh
```

### 4.2 编译算子工程

```bash
cd add_custom
bash build.sh
# 或指定构建目标 / CANN 路径：
# ASCEND_SOC_SERIES=Ascend910B ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/cann bash build.sh
```

编译成功后在 `build_out/` 目录生成自定义算子 run 安装包：

```
build_out/custom_opp_<os>_<arch>.run
```

### 4.3 安装算子包

```bash
# source CANN 环境变量（以默认安装路径为例）
source /usr/local/Ascend/cann/set_env.sh
# 默认安装（安装到 $ASCEND_OPP_PATH/vendors/customize）
./build_out/custom_opp_*.run
# 或指定安装目录（安装后需 source 包内 set_env.bash）
./build_out/custom_opp_*.run --install-path=<path>
```

安装后目录结构（默认安装场景）：

```
$ASCEND_OPP_PATH/vendors/customize/
├── op_api/
│   ├── include/
│   │   └── aclnn_add_custom.h      # aclnn 单算子调用头文件
│   └── lib/
│       └── libcust_opapi.so        # aclnn 单算子调用库
├── op_impl/ai_core/tbe/            # Kernel 二进制与实现源码
├── op_tiling/lib/liboptiling.so    # Tiling 库
└── op_proto/                       # 入图原型库
```

## 5. 验证方法

### 5.1 一键验证（推荐）

```bash
bash scripts/run_test.sh
```

脚本会自动：source CANN 环境 → 定位已安装的算子包（`op_api/lib/libcust_opapi.so`）→ 运行 `test_add_custom.py`。

### 5.2 手动验证

```bash
source /usr/local/Ascend/cann/set_env.sh
# 将算子包 aclnn 调用库加入动态链接路径（默认安装路径示例）
export LD_LIBRARY_PATH=$ASCEND_OPP_PATH/vendors/customize/op_api/lib:$LD_LIBRARY_PATH
python3 scripts/test_add_custom.py
# 指定 shape（2D，N2xN1）与随机种子：
python3 scripts/test_add_custom.py --shapes 4x32 16x512 3x7 1x17 --seed 42
```

验证逻辑：随机生成 2D float16（ND）张量 `x`、`y` → 上传设备 → 通过 aclnn 单算子 API（`aclnnAddCustomGetWorkspaceSize` + `aclnnAddCustom`）在 NPU 上执行算子 → 下载结果 `z` 并与 CPU 参考结果 `x + y` 逐元素比对（容差 rtol/atol = 2e-3）。默认覆盖对齐形状（`4x32`、`16x512`）与元素总数不满足对齐的形状（`3x7`、`1x17`），用于检验尾块处理。

### 5.3 其他验证场景

- **算子入图**：算子包已包含入图原型库（`op_proto`），可在 GE / 框架图中使用 `AddCustom` 算子完成入图验证；
- **性能验证**：可用 CANN Profiling 工具（msprof）对单算子调用进行性能分析。

## 6. 实现要点

### 6.1 Host 侧（op_host/add_custom.cpp）

- 算子原型注册：输入 `x`、`y` 与输出 `z` 均为必选，`DT_FLOAT16`、`FORMAT_ND`；
- `InferShape`：输出 shape 等于输入 `x` 的 shape；`InferDataType`：输出数据类型与输入 `x` 一致；
- `Tiling`：计算总元素个数 `totalLength`，设置 `NUM_BLOCKS`（8）个 AI Core，写入 `AddCustomTilingData`，workspace 为 0。

### 6.2 Kernel 侧（op_kernel/add_custom.cpp）

- **多核切分**：`blockNum` 个 AI Core 各负责 `ceil(totalLength / blockNum)` 个连续元素，最后一核处理剩余数据；数据量小于核数时，多余核直接返回；
- **双缓冲流水**：`TQue`（深度 2）管理片上缓冲，MTE2 搬入、VEC 计算（`Add`）、MTE3 搬出，通过 `SetFlag`/`WaitFlag` 做流水同步；
- **对齐处理**：`DataCopy` 要求搬运长度 32 字节对齐（half 即 16 个元素的整数倍），每轮搬运 `TILE_LENGTH = 4096` 个元素；末块中不足对齐的尾部（0~15 个元素）使用 `DataCopyPad` 搬运，保证任意 2D 形状下结果正确；
- **核函数类型**：仅使用 Vector 单元，入口设置 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)`。

## 7. 注意事项

- `CMakeLists.txt` 中 `ASCEND_SOC_SERIES`、`op_host/add_custom.cpp` 中 `AddConfig` 与 `npu-op_kernel_sources` 的 `OP_TYPE` 需与实际硬件 / 算子类型保持一致；修改构建目标后请使用新的构建目录；
- 编译产物（`build_out/`）仅在构建时生成，交付目录中不包含任何编译产物、日志与 Git 元数据；
- 验证脚本依赖已安装的算子包与可用设备，无硬件环境可仅执行编译验证（`bash build.sh`）。
