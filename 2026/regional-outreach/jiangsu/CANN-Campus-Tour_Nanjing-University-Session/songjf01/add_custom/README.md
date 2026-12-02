# add_custom 自定义算子工程

基于 Ascend C 编程语言开发的逐元素加法自定义算子工程，遵循 CANN 自定义算子（aclnn 单算子 API 形态）标准开发流程。

## 1. 算子功能

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom`（op 类型：`AddCustom`） |
| 数学公式 | `z = x + y`（逐元素加法） |
| 输入 | `x`、`y`：2D 张量，Shape 为 `[N2, N1]`，二者形状必须一致 |
| 输出 | `z`：2D 张量，Shape 与 `x` 相同 |
| 数据类型 | float16（fp16） |
| 数据格式 | ND |
| 调用方式 | aclnn 单算子 API：`aclnnAddCustomGetWorkspaceSize` / `aclnnAddCustom`（头文件 `aclnn_add_custom.h` 由构建系统自动生成） |

## 2. 工程结构

```
add_custom
├── CMakeLists.txt          # 顶层构建配置：声明算子包 (RUN 形态)，添加 op_host / op_kernel 子目录
├── build.sh                # 构建入口脚本
├── README.md               # 本说明文档
├── op_host                 # Host 侧实现
│   ├── CMakeLists.txt      # Host 侧构建配置：代码生成 + aclnn 库 / Tiling 库
│   ├── add_custom_tiling.h # Tiling 数据结构定义（Host / Kernel 共享）
│   └── add_custom.cpp      # 算子原型注册、Shape/类型推导、Host 侧 Tiling 实现
├── op_kernel               # Kernel 侧实现
│   ├── CMakeLists.txt      # Kernel 侧构建配置：核函数编译与打包
│   └── add_custom.cpp      # Ascend C 核函数实现（z = x + y）
└── scripts                 # 辅助脚本与验证脚本
    ├── deploy.sh           # 算子包部署脚本
    ├── test_aclnn.cpp      # aclnn 单算子 API 调用验证程序（C++）
    └── run_test.py         # 端到端验证脚本（编译并运行 test_aclnn.cpp）
```

## 3. 适用环境

### 3.1 硬件

默认构建目标为 **Ascend 910B**（Atlas A2 系列，如 Atlas 800I A2 推理服务器）。
其他 AI 处理器（如 Ascend 310P 系列）需同时修改两处并保持取值一致：

1. `op_host/add_custom.cpp` 中 `AddConfig("ascend910b")`；
2. 构建参数 `ASCEND_SOC_SERIES`（见下文编译命令）。

具体各产品对应的构建目标取值，以所安装 CANN 版本的《产品形态说明》为准。

### 3.2 软件

| 软件 | 版本要求 | 说明 |
| --- | --- | --- |
| 操作系统 | Linux（x86_64 / aarch64） | 昇腾算子编译与运行环境 |
| CANN | 8.0 及以上（建议 8.5） | 提供 ASC CMake modules（`npu_op_*` 系列接口）与编译工具链 |
| CMake | ≥ 3.19 | 构建系统 |
| GCC / G++ | ≥ 7.5 | C++ 编译器（Host 侧与验证程序） |
| Python 3 | 与 CANN 版本要求一致 | 运行验证脚本 |

每次打开新终端后，先加载 CANN 环境变量：

```bash
source /usr/local/Ascend/cann/set_env.sh
```

## 4. 编译

在工程根目录执行（构建入口为 `build.sh`）：

```bash
# 默认: CANN 路径 /usr/local/Ascend/cann，构建目标 ascend910b
./build.sh

# 显式指定 CANN 包路径与构建目标 (计算单元)
./build.sh /usr/local/Ascend/cann ascend910b
```

等价的底层 cmake 命令（`CMakeLists.txt` 为构建配置）：

```bash
cmake -S . -B build \
    -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/cann \
    -DASCEND_SOC_SERIES=ascend910b
cmake --build build --target binary package --parallel 8
```

编译成功后，产物输出在 `build/` 目录，为 `.run` 格式的算子安装包：

```
build/custom_opp_customize*.run
```

编译过程完成以下工作：

1. 基于 `op_host` 源码自动生成 aclnn 单算子调用代码（`aclnn_add_custom.h` / `aclnn_add_custom.cpp`）；
2. 编译 Host 侧 Tiling 库 `libcust_opmaster_rt2.0.so` 与 aclnn 调用库 `libcust_opapi.so`；
3. 编译 Kernel 侧核函数二进制（加载 Tiling 库）；
4. 打包生成 `custom_opp_*.run` 算子安装包。

## 5. 部署

在工程根目录执行：

```bash
sh build/custom_opp_*.run
```

或使用部署脚本：

```bash
bash scripts/deploy.sh
```

安装完成后，算子库与头文件部署到 `$ASCEND_OPP_PATH/vendors/customize/` 下：

```
vendors/customize
├── op_api        # 单算子 API 头文件 (aclnn_add_custom.h) 和动态库 (libcust_opapi.so)
├── op_impl       # 核函数 (Kernel) 二进制 (.o) 和 Tiling 动态库
├── scripts       # 算子包维护脚本
└── version.info  # 版本信息
```

调用算子的应用需将单算子 API 库加入动态库搜索路径：

```bash
export LD_LIBRARY_PATH=${ASCEND_OPP_PATH}/vendors/customize/op_api/lib/:${LD_LIBRARY_PATH}
```

## 6. 验证方法

验证脚本统一放在 `scripts/`。前置条件：CANN 环境已加载、算子已编译（`./build.sh`）并部署（`bash scripts/deploy.sh`）。

```bash
python3 scripts/run_test.py
```

可选参数：

```bash
python3 scripts/run_test.py --cann-path /usr/local/Ascend/cann --device-id 0 --vendor customize
```

脚本执行内容：

1. 定位 CANN 头文件/库路径与算子包部署路径（检查 `aclnn_add_custom.h` 是否存在）；
2. 编译 `scripts/test_aclnn.cpp` 得到验证可执行文件；
3. 运行验证程序：对以下多组 2D fp16 shape 依次调用 `aclnnAddCustom`，将 NPU 输出与 Host 侧参考值逐元素比对（测试值取小整数，fp16 下加法结果精确可表示）：

| Shape | 元素个数 | 覆盖点 |
| --- | --- | --- |
| `[8, 2048]` | 16384 | 常规形状 |
| `[2, 128]` | 256 | 小 shape（部分 AICore 无数据） |
| `[4, 1001]` | 4004 | 不能被核数/tile 整除，覆盖尾部数据路径 |
| `[3, 777]` | 2331 | 非 2 的幂形状，覆盖尾部数据路径 |
| `[16, 4096]` | 65536 | 较大 shape |

4. 全部用例通过时，验证程序输出 `test pass`，`run_test.py` 以退出码 0 结束。

手动验证（等价方式）：

```bash
g++ -std=c++17 -o /tmp/add_custom_test scripts/test_aclnn.cpp \
    -I/usr/local/Ascend/cann/include \
    -I${ASCEND_OPP_PATH}/vendors/customize/op_api/include \
    -L/usr/local/Ascend/cann/lib64 \
    -L${ASCEND_OPP_PATH}/vendors/customize/op_api/lib \
    -lcust_opapi -lnnopbase -lacl_rt

LD_LIBRARY_PATH=${ASCEND_OPP_PATH}/vendors/customize/op_api/lib/:$LD_LIBRARY_PATH \
    /tmp/add_custom_test 0
```

## 7. 实现说明

### 7.1 Host 侧（`op_host/add_custom.cpp`）

- **算子原型注册**（`namespace ops`）：`AddCustom` 注册输入 `x`、`y` 与输出 `z`，均为 float16 / ND，`AddConfig` 指定构建目标；
- **Shape 推导**（`InferShape`）：校验输入为 2D 且 `x`、`y` 形状一致，输出 `z` 形状与 `x` 相同；
- **数据类型推导**（`InferDataType`）：输出类型与输入一致；
- **Tiling 实现**（`optiling::TilingFunc`）：设置 AICore 并发数（`NUM_BLOCKS = 8`），将总元素个数 `totalLength = N2 * N1` 写入 Tiling 数据结构，本算子不需要 workspace。

### 7.2 Kernel 侧（`op_kernel/add_custom.cpp`）

- **数据切分**：每个 AICore 按 `[totalLength * blockIdx / blockNum, totalLength * (blockIdx + 1) / blockNum)` 精确切分一段连续数据，无遗漏、无重叠；小 shape 下分不到数据的核直接返回；
- **循环搬运计算**：每核内部以 1024 个元素（2KB）为粒度循环执行 `DataCopy`（GM→UB）→ `Add`（Vector 加法）→ `DataCopy`（UB→GM），最后一块按实际长度处理，支持任意 2D shape；
- **流水同步**：通过 `SetFlag` / `WaitFlag` 管理 MTE2（GM→UB）、Vector、MTE3（UB→GM）三条流水线的事件同步，保证搬运与计算的先后顺序正确；
- **Tiling 解析**：入口函数通过 `GET_TILING_DATA` 反序列化 Tiling 数据（`REGISTER_TILING_DEFAULT` 注册结构体类型）。

数据流：

```
GM(x) --MTE2--> UB(x) --\
                         --> Vector(Add) --> UB(z) --MTE3--> GM(z)
GM(y) --MTE2--> UB(y) --/
```

## 8. 常见问题

| 现象 | 排查方向 |
| --- | --- |
| cmake 配置阶段报 `find_package(ASC REQUIRED)` 找不到 | CANN 未安装或路径不对：检查 `-DASCEND_CANN_PACKAGE_PATH` / `build.sh` 第一个参数是否指向 CANN 软件包根目录；确认已执行 `source /usr/local/Ascend/cann/set_env.sh` |
| 运行验证程序报 `libcust_opapi.so: cannot open shared object` | 未设置 `LD_LIBRARY_PATH` 或算子未部署：确认已执行部署且 `LD_LIBRARY_PATH` 包含 `${ASCEND_OPP_PATH}/vendors/customize/op_api/lib/` |
| 调用算子失败 / 报算子不存在 | 算子包未部署，或部署的构建目标与当前设备计算单元不一致 |
| 算子执行超时或结果错误 | 检查 Kernel 侧 `AddConfig` 与 `ASCEND_SOC_SERIES` 是否一致；确认输入为 2D、fp16、ND 且 `x`、`y` 同形状 |
