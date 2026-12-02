# add_custom 自定义算子工程

## 1. 算子功能

- **算子名称**: `add_custom`
- **算子功能**: 对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`
- **数学公式**: `z = x + y`
- **Shape 形状**: 2 维 `[N2, N1]`
- **数据类型**: float16（fp16）
- **数据格式**: ND
- **计算单元**: AI Core（向量计算），使用 **Ascend C** 编程语言实现
- **调用方式**: 单算子 API（aclnn），调用接口为 `aclnnAddCustom` / `aclnnAddCustomGetWorkspaceSize`

## 2. 工程目录结构

```
add_custom/
├── CMakeLists.txt              # 工程顶层构建配置（声明算子包，添加子目录）
├── build.sh                    # 构建入口脚本
├── README.md                   # 本文档
├── op_host/                    # Host 侧实现
│   ├── CMakeLists.txt          # Host 侧构建配置（代码生成、Tiling 库、aclnn 库）
│   ├── add_custom_tiling.h     # Tiling 数据结构定义（Host/Kernel 两侧共享）
│   └── add_custom.cpp          # 算子原型注册、Shape/类型推导、Tiling 实现
├── op_kernel/                  # Kernel 侧实现
│   ├── CMakeLists.txt          # Kernel 侧构建配置（编译 Ascend C 核函数）
│   └── add_custom.cpp          # Ascend C 核函数实现（z = x + y）
└── scripts/                    # 辅助脚本与验证脚本
    ├── install.sh              # 部署脚本：将编译产物 .run 包部署到 CANN
    ├── run_test.sh             # 验证入口：编译并运行端到端验证程序
    └── verify_add_custom.cpp   # 端到端验证程序（acl + aclnn 调用，逐元素比对）
```

## 3. 适用环境

| 项目 | 要求 |
| --- | --- |
| 操作系统 | Linux（如 Ubuntu 20.04 / 22.04） |
| CANN 工具包 | 提供 ASC CMake modules（`find_package(ASC)`、`npu_op_*` 系列接口）的 CANN 版本，参见 CANN 官方文档《Aclnn 算子工程化开发快速入门》 |
| AI 处理器 | 默认构建目标 `ascend910b`（Atlas A2 训练系列等），可按需更换 |
| 编译工具链 | CMake ≥ 3.19、GCC/G++ ≥ 7.5、Make、Python3（版本要求与所用 CANN 一致） |
| 环境变量 | `source /usr/local/Ascend/cann/set_env.sh`（按实际安装路径调整） |

> **更换构建目标说明**: 若目标芯片不是 `ascend910b`，需同时修改以下两处并保持一致：
> 1. 根目录 `CMakeLists.txt` 中的 `ASCEND_SOC_SERIES`（或通过 `./build.sh <目标系列>` 传入）；
> 2. `op_host/add_custom.cpp` 中 `AddConfig("ascend910b")` 的取值。
>
> 可使用的系列名称以所安装 CANN 版本支持的范围为准（如 `ascend910`、`ascend910b`、`ascend310p3` 等）。

## 4. 编译命令

```bash
# 1. 加载 CANN 环境变量（路径按实际安装位置调整）
source /usr/local/Ascend/cann/set_env.sh

# 2. 进入工程根目录并执行构建入口脚本
cd add_custom
chmod +x build.sh                 # Windows 上拷贝到 Linux 后首次执行需要
./build.sh                        # 默认目标 ascend910b
# 或指定构建目标:
./build.sh ascend910b
```

`build.sh` 内部等价于以下命令：

```bash
cmake -S . -B build -DASCEND_SOC_SERIES=ascend910b
cmake --build build --target binary package --parallel 8
```

编译成功后，`build/` 目录下会生成 `.run` 格式的算子安装包（如 `*_opp_*.run`），其中包含：

- 核函数二进制（`.o`）
- Tiling 动态库（`libcust_optiling.so`）
- 单算子 API 头文件与动态库（`aclnn_add_custom.h`、`libcust_opapi.so`）

## 5. 部署算子

```bash
# 方式一：使用部署脚本
./scripts/install.sh

# 方式二：手动执行 .run 安装包
chmod +x build/*_opp_*.run
./build/*_opp_*.run
```

部署完成后，算子库与头文件位于 `$ASCEND_OPP_PATH/vendors/customize/` 下：

```
customize/
├── op_api        # 单算子 API 头文件和动态库（aclnn_add_custom.h、libcust_opapi.so）
├── op_impl       # 核函数二进制（.o）和 Tiling 动态库
├── scripts       # 算子包维护脚本
└── version.info  # 版本信息
```

调用前需设置单算子 API 库路径：

```bash
export LD_LIBRARY_PATH=$ASCEND_OPP_PATH/vendors/customize/op_api/lib/:$LD_LIBRARY_PATH
```

## 6. 验证方法

```bash
./scripts/run_test.sh
```

验证脚本 `scripts/run_test.sh` 会完成以下步骤：

1. 检查 CANN 环境变量与算子部署状态（未部署时提示先执行 `./build.sh && ./scripts/install.sh`）；
2. 使用 g++ 编译 `scripts/verify_add_custom.cpp`（链接 CANN ACL 库与算子包 `cust_opapi` 库）；
3. 运行验证程序，其流程为：
   - 初始化 ACL 与设备 0；
   - 构造 2 维 float16 ND 输入张量 `x`、`y`（Shape: `[8, 2048]`）并拷入设备内存；
   - 通过 `aclnnAddCustomGetWorkspaceSize` + `aclnnAddCustom` 执行算子；
   - 将输出 `z` 拷回 Host，与 `x + y` 逐元素比对（float16 容差 1e-2）。

**验证通过标志**: 程序输出 `test pass`，脚本退出码为 0。

**常见失败检查**:
- 输出 `ACL Error` / `ACL RT Error`：检查 CANN 环境变量是否加载、算子是否部署成功；
- 动态库 not found：检查 `LD_LIBRARY_PATH` 是否包含 `op_api/lib` 目录；
- 输出 `test failed`：核对 Host 侧 Tiling 与 Kernel 侧实现是否匹配（如 `NUM_BLOCKS` 与数据规模）。

## 7. 关键实现说明

- **Host 侧**（`op_host/add_custom.cpp`）：
  - `TilingFunc` 计算输入张量总元素数 `totalLength` 并写入 `AddCustomTilingData`，同时通过 `SetSimdNumBlocks(8)` 设置参与计算的 AI Core 数量；
  - `InferShape` 校验 `x`、`y` Shape 一致并将输入 Shape 赋给输出；`InferDataType` 将输入数据类型赋给输出；
  - `AddCustom` 类完成算子原型注册（输入/输出名称、数据类型 `DT_FLOAT16`、数据格式 `FORMAT_ND`、推导函数与 Tiling 函数关联、`AddConfig` 声明支持的 AI 处理器）。
- **Kernel 侧**（`op_kernel/add_custom.cpp`）：
  - 数据按 AI Core 均分（余数分给前几个 Core），每个 Core 内按 `TILE_LENGTH = 1024` 元素切分为 Block 循环处理，末块按实际长度处理；
  - 数据流：`GM →(DataCopy)→ L1/UB →(Add)→ L1/UB →(DataCopy)→ GM`，使用 `BUFFER_NUM = 2` 双缓冲队列（`TQue`）实现流水。

## 8. 文件清单

| 路径 | 说明 |
| --- | --- |
| `CMakeLists.txt` | 工程顶层构建配置 |
| `build.sh` | 构建入口脚本 |
| `README.md` | 工程文档 |
| `op_host/CMakeLists.txt` | Host 侧构建配置 |
| `op_host/add_custom.cpp` | Host 侧实现（原型注册、推导、Tiling） |
| `op_host/add_custom_tiling.h` | Tiling 数据结构定义（共享头文件） |
| `op_kernel/CMakeLists.txt` | Kernel 侧构建配置 |
| `op_kernel/add_custom.cpp` | Kernel 侧 Ascend C 核函数实现 |
| `scripts/install.sh` | 算子包部署脚本 |
| `scripts/run_test.sh` | 端到端验证入口脚本 |
| `scripts/verify_add_custom.cpp` | 端到端验证程序 |
