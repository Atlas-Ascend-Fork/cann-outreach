# AddCustom 自定义算子开发指南

## 1. 算子定义

| 项目 | 内容 |
| --- | --- |
| 算子名称（原型名） | `AddCustom`（CamelCase，CANN 约定；kernel 函数名为 `add_custom`） |
| 功能 | 对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z` |
| 数学公式 | `z = x + y` |
| 输入 | `x`（required）、`y`（required） |
| 输出 | `z`（required） |
| Shape | 2 维 `[N2, N1]`，尺寸任意（输出 shape 与输入 `x` 相同） |
| 数据类型 | `float16` |
| 数据格式 | `ND` |

> CANN 中算子原型名采用 CamelCase（`AddCustom`），kernel 入口函数与工程目录名采用 snake_case（`add_custom`），这是官方模板的命名惯例。

## 2. 目录结构

```
add_custom/
├── README.md                     # 本文件
├── add_custom.json               # 算子原型定义（msopgen 输入，唯一需人工编写后生成工程的文件）
├── build.sh                      # 编译入口脚本（cmake 配置 + 编译 + 收集算子安装包）
├── build/                        # CMake 构建目录（构建中间产物，编译时自动创建，不纳入版本管理）
├── op_host/
│   └── add_custom.cpp            # [需修改] Host 侧：Tiling 函数、InferShape/InferDataType、OpDef 注册
├── op_kernel/
│   ├── add_custom.cpp            # [需修改] Kernel 侧：AscendC 计算实现
│   └── add_custom_tiling.h       # [需修改] TilingData 结构定义（Host/Kernel 共享）
├── scripts/
│   ├── install.sh                # 安装脚本：安装 .run 算子包到 $ASCEND_OPP_PATH/vendors/customize/
│   └── uninstall.sh              # 卸载脚本：移除已安装的算子
└── test/
    └── test_add_custom_aclnn.cpp # aclnn 两段式接口测试程序
```

`op_host/`、`op_kernel/`、`op_kernel/add_custom_tiling.h` 为本算子的核心实现文件；
`add_custom.json` 是算子原型定义；`build.sh` 是编译入口脚本；
`scripts/` 包含算子包安装/卸载脚本；`build/` 为 CMake 构建中间产物目录（编译时自动创建）；
其余工程骨架（`cmake/`、`framework/`、各级 `CMakeLists.txt`、`CMakePresets.json`）由 `msopgen` 工具自动生成，无需手写。

## 3. 环境要求

- 昇腾 AI 处理器（示例以 `Ascend910B` 为例，可按实际型号替换）
- CANN 软件包（推荐 8.x），已安装并配置环境变量
- Linux x86_64 开发机（算子交叉编译目标为 NPU）

> Windows 机器仅用于编写代码；实际 `msopgen` 生成工程、编译、安装、测试需在装有 CANN 的 Linux + NPU 环境进行。

## 4. 开发流程

### 4.1 准备原型定义

`add_custom.json` 已写好（见本目录）。其中 `op` 字段为原型名 `AddCustom`，
`input_desc`/`output_desc` 的 `format` 与 `type` 列表长度一致、一一对应。

### 4.2 生成算子工程骨架

```bash
# source CANN 环境（路径按实际安装位置调整）
source /usr/local/Ascend/cann/set_env.sh

# 查询 AI 处理器型号（用于 -c 参数）
npu-smi info    # “Name” 取值前加 Ascend，如 Ascend910B

# 生成工程骨架
msopgen gen -i ./add_custom.json -c ai_core-ascend910b -lan cpp -out AddCustom
```

生成后得到 `AddCustom/` 工程目录，包含 `build.sh`、`cmake/`、`CMakeLists.txt`、`CMakePresets.json`、
`framework/`、`op_host/`、`op_kernel/`、`scripts/` 等。

### 4.3 替换实现文件

将本目录下的三个核心实现文件覆盖到生成的工程对应位置：

| 本目录文件 | 覆盖到 |
| --- | --- |
| `op_host/add_custom.cpp` | `AddCustom/op_host/add_custom.cpp` |
| `op_kernel/add_custom.cpp` | `AddCustom/op_kernel/add_custom.cpp` |
| `op_kernel/add_custom_tiling.h` | `AddCustom/op_kernel/add_custom_tiling.h` |

> `op_host/add_custom.cpp` 中 `AddConfig("Ascend910B")` 与 `CMakePresets.json` 的 `ASCEND_COMPUTE_UNIT`
> 需保持一致，按实际芯片型号替换。

### 4.4 编译

```bash
cd AddCustom
./build.sh               # 默认使用 CMakePresets.json 中配置的芯片型号
./build.sh Ascend910B    # 或显式指定芯片型号
```

算子安装包（`.run` 格式）输出到 `build_out/` 目录
（构建中间产物生成在 `build/` 目录）。

### 4.5 部署

可直接运行 `.run` 包，或使用安装脚本：

```bash
# 方式一：直接运行 .run 包
./build_out/custom_opp_*.run

# 方式二：使用安装脚本（自动查找 build_out/ 下最新的 .run 包）
./scripts/install.sh
```

安装后算子库与头文件部署到 `$ASCEND_OPP_PATH/vendors/customize/` 下：

```
customize
├── op_api      # 单算子 API 头文件（aclnn_add_custom.h）与动态库（libcust_opapi.so）
├── op_impl     # Kernel 二进制（.o）与 Tiling 动态库
├── op_proto    # 算子原型动态库
├── framework   # AI 框架适配插件
└── scripts     # 算子包维护脚本
```

设置单算子 API 库路径：

```bash
export LD_LIBRARY_PATH=$ASCEND_OPP_PATH/vendors/customize/op_api/lib/:$LD_LIBRARY_PATH
```

卸载算子：

```bash
./scripts/uninstall.sh
```

### 4.6 编译并运行测试

将 `test/test_add_custom_aclnn.cpp` 拷贝到测试位置，编译并运行（示例）：

```bash
g++ -o test_add_custom test_add_custom_aclnn.cpp \
    -I${ASCEND_HOME_PKG}/include \
    -I${ASCEND_OPP_PATH}/vendors/customize/op_api/include \
    -L${ASCEND_HOME_PKG}/lib64 \
    -L${ASCEND_OPP_PATH}/vendors/customize/op_api/lib \
    -lacl_rt -lcust_opapi \
    -Wl,-rpath,${ASCEND_HOME_PKG}/lib64 \
    -Wl,-rpath,${ASCEND_OPP_PATH}/vendors/customize/op_api/lib

./test_add_custom     # 期望输出 PASS
```

## 5. 关键设计说明

### 5.1 TilingData 结构（`op_kernel/add_custom_tiling.h`）

| 字段 | 含义 |
| --- | --- |
| `totalLength` | 总元素个数（`x` 的 `N2 * N1`） |
| `coreCount` | 每个非尾部核的基础数据长度（16 元素对齐） |
| `tileLength` | 流水线每次搬运/计算的分块元素数（16 的倍数） |

该结构由 Host 侧 `TilingFunc` 填充，Kernel 侧通过 `GET_TILING_DATA` 反序列化读取。

### 5.2 多核数据切分（Host `TilingFunc` + Kernel `Init`）

- `coreCount = ceil(totalLength / coreNum)`，再向上取整到 16 元素对齐，
  保证各核 GM 起始地址 `coreCount * blockIdx` 按 half 向量单元（16 元素）对齐，满足 `DataCopy` 对齐要求。
- 最后一个参与计算的核处理剩余全部数据（含余数）；当数据不足以让每个核都分到对齐段时，
  起点越过总长的核直接跳过（`thisLength = 0`），避免 GM 越界读。
- 切分保证 `[0, totalLength)` 连续覆盖、无重叠、无空洞。

### 5.3 尾部处理（Kernel `Compute`/`CopyIn`/`CopyOut`）

- 每核数据长度 `thisLength` 按 `tileLength` 分块，最后一块可能为 `< tileLength` 的尾部块。
- 向量计算 `Add` 要求计算长度为 16 元素对齐，因此尾部块按 `AlignUp(length, 16)` 计算
  （UB 空间充足，越界部分为无效数据，不影响正确性）；
- GM 侧 `DataCopy` 只读写实际 `length`，不产生 GM 越界。

### 5.4 队列流水线（`TPipe`/`TQue`）

- 采用 `BUFFER_NUM = 4` 深度的 VECIN/VECOUT 队列，使 MTE2（GM→UB）、Vector（计算）、MTE3（UB→GM）
  三阶段并行重叠，提升利用率。
- `Process` 分序言段（预取前 `BUFFER_NUM-1` 块）、稳态段（预取+计算+写回推进）、收尾段（排空结果）三段。
- 队列容量与 `BUFFER_NUM` 匹配，预取/消费节奏保证不阻塞、不越界。

## 6. 常见问题

- **`AddConfig` 与 `CMakePresets.json` 型号不一致**：会导致编译或加载失败，二者必须一致。
- **`DataCopy` 对齐错误**：检查 `coreCount`/`tileLength` 是否为 16 元素对齐（half 向量单元）。
- **结果尾部错误**：确认 `Compute` 中计算长度用了对齐值、`CopyOut` 写回用实际长度。
- **aclnn 头文件找不到**：确认算子包已安装且 `LD_LIBRARY_PATH`/编译 include 路径指向 `op_api` 目录。
