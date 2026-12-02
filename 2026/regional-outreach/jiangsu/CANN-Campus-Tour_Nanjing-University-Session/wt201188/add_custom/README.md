# AddCustom 算子工程

基于 Ascend C 编程语言实现的自定义逐元素加法算子（`add_custom`）。

## 1. 算子功能

对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`，数学公式为：

```
z = x + y
```

| 张量 | 角色 | Shape 形状 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| `x` | 输入 | 2 维 `[N2, N1]` | float16 | ND |
| `y` | 输入 | 2 维 `[N2, N1]` | float16 | ND |
| `z` | 输出 | 2 维 `[N2, N1]`（与 x 相同） | float16 | ND |

> 约束：`x` 与 `y` 必须为 2 维且形状一致（Host 侧 Tiling 中做合法性校验）。

## 2. 适用环境

| 项目 | 要求 |
| --- | --- |
| AI 处理器 | 昇腾 910B（Atlas 800I A2 推理 / Atlas 800T A2 训练 等 A2 系列产品） |
| CANN 软件 | CANN 8.5.0 及以上（提供 ASC CMake modules，即 `find_package(ASC)` 与 `npu_op_*` 接口） |
| 操作系统 | CANN 支持的 Linux 发行版（驱动、固件、CANN 软件包已安装） |
| 开发工具 | CMake ≥ 3.19、GCC/G++ ≥ 7.5、Python3（版本与所用 CANN 要求一致） |

> 说明：昇腾 CANN 仅在 Linux 环境下编译运行。本工程可在任意平台编辑，
> 请整目录拷贝到安装了 CANN 的 Linux NPU 服务器上进行编译与验证。
> 若使用其他 AI 处理器系列（如 Ascend 310P），请同时修改
> 顶层 `CMakeLists.txt` 中 `ASCEND_SOC_SERIES` 与 `op_host/add_custom.cpp` 中
> `AICore().AddConfig(...)` 两处取值，并保持二者一致。

### 环境变量

每次打开新终端后，先加载 CANN 环境变量：

```bash
source /usr/local/Ascend/cann/set_env.sh   # 或你的 CANN 安装路径
```

## 3. 工程结构

```text
add_custom
├── build.sh                    # 构建入口脚本
├── CMakeLists.txt              # 构建配置（顶层，声明算子包并引入子目录）
├── README.md                   # 本文档
├── op_host                     # Host 侧实现
│   ├── CMakeLists.txt          # Host 侧构建配置（aclnn 代码生成、Tiling/原型库编译）
│   ├── add_custom_tiling.h     # Tiling 数据结构定义（Host 与 Kernel 共享）
│   └── add_custom.cpp          # 算子原型注册、shape/数据类型推导、Tiling 实现
├── op_kernel                   # Kernel 侧实现
│   ├── CMakeLists.txt          # Kernel 侧构建配置（Ascend C 核函数编译）
│   └── add_custom.cpp          # 核函数实现（三级流水 + 双缓冲）
└── scripts                     # 辅助脚本与验证脚本
    ├── check_env.sh            # 环境检查（CANN 环境变量、NPU 设备、算子包部署）
    ├── run_test.sh             # 一键验证（编译并运行 aclnn 单算子 API 验证程序）
    └── test_add_custom.cpp     # 验证程序（aclnn 单算子 API 调用与结果校验）
```

## 4. 编译

在工程根目录执行：

```bash
cd add_custom
./build.sh
```

编译成功后，在 `build/` 目录下生成 `.run` 格式的算子安装包
（如 `custom_opp_ubuntu_x86_64.run`）。

编译、打包并安装算子包（部署到 `${ASCEND_OPP_PATH}/vendors/customize/`）：

```bash
./build.sh -p
```

安装完成后的部署目录结构：

```text
${ASCEND_OPP_PATH}/vendors/customize
├── op_api        # 单算子 API 头文件和动态库（aclnn_add_custom.h、libcust_opapi.so）
├── op_impl       # 核函数（Kernel）二进制（.o）和 Tiling 动态库
├── scripts       # 算子包维护脚本
└── version.info  # 版本信息
```

其他参数：

```bash
./build.sh -t ascend910b   # 指定构建目标（默认 ascend910b）
./build.sh -c              # 清理 build 目录
./build.sh -h              # 查看帮助
```

## 5. 验证方法

### 5.1 环境检查

```bash
bash scripts/check_env.sh
```

### 5.2 运行算子验证

前置条件：已执行 `./build.sh -p` 完成算子包安装。

```bash
bash scripts/run_test.sh
```

脚本会编译 `scripts/test_add_custom.cpp` 并运行，验证流程为：

1. 构造 shape 为 `[8, 2048]`、float16、ND 格式的输入 `x`、`y`（共 16384 个元素）；
2. 通过 aclnn 单算子 API（`aclnnAddCustomGetWorkspaceSize` / `aclnnAddCustom`）调用 `add_custom`；
3. 将设备侧输出 `z` 拷回 Host，与 `x + y` 参考结果逐元素比对。

输出 `test pass` 表示验证成功。

> 数据量说明：当前 Kernel 采用静态分块编译
> （`BUFFER_NUM=2`、`STATIC_TILE_LENGTH=128`），要求
> `totalLength / NUM_BLOCKS(8) / TILE_NUM(8) / BUFFER_NUM(2) == 128`，
> 即数据量为 16384 个元素，例如 shape `[8, 2048]`。
> 若需支持其他数据量，可按比例调整 Host 侧 `TILE_NUM` 与 Kernel 侧 `STATIC_TILE_LENGTH`。

## 6. 关键实现说明

### 6.1 Host 侧（op_host/add_custom.cpp）

- 算子原型注册：`ops::AddCustom` 定义输入 `x`/`y`、输出 `z`（float16、ND），
  关联 shape 推导、数据类型推导与 Tiling 函数，并通过 `OP_ADD(AddCustom)` 完成注册；
- Tiling 实现：`optiling::TilingFunc` 校验 `x`/`y` 为 2 维且形状一致，
  计算总数据量 `totalLength`，设置参与计算的核数 `NUM_BLOCKS=8` 与每核分块数 `TILE_NUM=8`，
  并声明 workspace 大小为 0。

### 6.2 Kernel 侧（op_kernel/add_custom.cpp）

- 采用 `MTE2 搬入 -> Vector 计算 -> MTE3 回写` 三级流水，
  双缓冲（`BUFFER_NUM=2` 个分块并行）提升搬数与计算的并行度；
- 通过 `SetFlag` / `WaitFlag` 硬件事件（`MTE2_V`、`V_MTE3`、`V_MTE2`、`MTE3_V`）
  完成搬运与计算之间的同步；
- 每个 AI Core 通过 `GetBlockIdx()` 切分负责的数据段；
  核函数入口参数顺序固定为“输入、输出、workspace、tiling”。

## 7. 常见问题

| 问题 | 处理建议 |
| --- | --- |
| `find_package(ASC)` 失败 | CANN 版本过低或未加载环境变量；确认已 `source set_env.sh` 且 CANN ≥ 8.5.0 |
| 编译报错提示算子型号不匹配 | 确认 `CMakeLists.txt` 的 `ASCEND_SOC_SERIES` 与 `AddConfig(...)` 取值一致 |
| 运行时报 `libcust_opapi.so: cannot open shared object file` | 未安装算子包或未设置库路径；执行 `./build.sh -p`，或 `export LD_LIBRARY_PATH=${ASCEND_OPP_PATH}/vendors/customize/op_api/lib:$LD_LIBRARY_PATH` |
| 验证输出 `test failed` | 检查 shape 数据量是否满足 16384 个元素，以及 Host/Kernel 侧 Tiling 参数是否配套 |
