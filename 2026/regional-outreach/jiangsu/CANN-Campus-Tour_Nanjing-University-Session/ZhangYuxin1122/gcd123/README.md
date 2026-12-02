# Gcd123 自定义算子（AscendC 框架）

基于 AscendC 框架开发的最大公约数（GCD）自定义算子，支持 4 维输入输出与 Broadcast（广播）语义。

## 算子规格

| 项目 | 说明 |
|------|------|
| 算子名称 | `Gcd123`（OpType，Kernel 入口函数名为 `gcd123`） |
| 功能 | 逐元素求最大公约数 `out = GCD(self, other)` |
| 输入 | `self`、`other`，共 2 个输入 |
| 输出 | `out`，1 个输出 |
| Shape | 4 维，如 `[N4, N3, N2, N1]` |
| Broadcast | `self` 与 `other` 逐维满足广播关系（相等或其一为 1）；`out` 的 Shape 为两者广播后的 Shape（逐维取较大值） |
| 数据类型 | `float16` |
| 数据格式 | `ND` |

### GCD 语义说明

GCD 在数学上定义于整数，本算子在 `float16` 存储格式下按以下语义计算：

1. 输入 `float16` 值四舍五入转为 `int32`（`±inf` / `NaN` 按 0 处理）；
2. 取绝对值后按欧几里得算法求整数最大公约数；
3. 结果转回 `float16` 写出。

特例：`GCD(0, x) = x`，`GCD(0, 0) = 0`；负数按绝对值参与计算。

> 命名说明：CANN 要求 OpType 采用大驼峰命名（首字符为大写字母），因此需求中的算子名 `gcd123` 注册为 `Gcd123`；
> Kernel 入口函数与编译产物文件名为 `gcd123`，单算子 API 为 `aclnnGcd123` / `aclnnGcd123GetWorkspaceSize`。

## 工程目录结构

```
gcd123/
├── CMakeLists.txt            // 顶层：声明算子包、构建目标
├── build.sh                  // 编译入口脚本（等价于 scripts/build_op.sh）
├── op_host/
│   ├── CMakeLists.txt        // Host 侧构建（代码生成 + Tiling/API/原型库）
│   └── gcd123.cpp            // 算子原型注册、图模式 shape/dtype 推导、Tiling 实现
├── op_kernel/
│   ├── CMakeLists.txt        // Kernel 侧构建（AscendC 编译）
│   ├── gcd123.cpp            // AscendC 核函数实现（Broadcast 映射 + GCD）
│   └── gcd123_tiling.h       // Tiling 数据结构（Host/Kernel 共享）
├── scripts/
│   ├── env.sh                // 环境配置（CANN 路径、库搜索路径）
│   ├── build_op.sh           // 算子编译
│   ├── install_op.sh         // 算子包安装
│   ├── uninstall_op.sh       // 算子包卸载（带二次确认）
│   └── run_ut.sh             // 单元测试编译与运行
└── ut/
    ├── CMakeLists.txt        // 单元测试构建
    └── test_gcd123.cpp       // aclnn 单算子 API 单元测试
```

## 脚本说明

所有脚本为 bash 脚本（在 Linux NPU 机器上运行），均在项目根目录下执行：

| 脚本 | 功能 | 用法 |
|------|------|------|
| `scripts/env.sh` | 环境配置：加载 CANN 环境变量、加入算子 API 库路径 | `source scripts/env.sh` |
| `scripts/build_op.sh` | 编译算子，生成 `build/custom_opp_*.run` 安装包 | `./scripts/build_op.sh [构建目标]` |
| `scripts/install_op.sh` | 安装算子包 | `./scripts/install_op.sh [安装目录]` |
| `scripts/uninstall_op.sh` | 卸载算子包（删除 vendors 目录，需输入 yes 确认） | `./scripts/uninstall_op.sh` |
| `scripts/run_ut.sh` | 编译并运行 aclnn 单元测试 | `./scripts/run_ut.sh` |

> 若 CANN 安装路径不是默认的 `/usr/local/Ascend/cann`，先 `export ASCEND_HOME=<实际路径>` 再使用脚本。

## 环境要求

- Linux 机器，安装昇腾 NPU 驱动与固件（`npu-smi info` 可查到设备）
- CANN 8.x（本工程的 `npu_op_*` CMake 接口与 `OpDef` C++ 注册方式对应 CANN 8.x；CANN 7.x 适配方法见文末）
- CMake ≥ 3.19

## 编译

```bash
# 1. 加载 CANN 环境变量
source /usr/local/Ascend/cann/set_env.sh

# 2. 编译（按实际芯片系列指定构建目标；需同时修改 op_host/gcd123.cpp 中 AddConfig 的取值）
cd gcd123
./build.sh ascend910b          # 或 ./scripts/build_op.sh ascend910b（等效，自动加载环境配置）
```

> `ASCEND_SOC_SERIES` 的取值需与芯片实际系列对应（如 `ascend910b` / `ascend910_93` / `ascend310p`），
> 且必须与 `op_host/gcd123.cpp` 中 `this->AICore().AddConfig(...)` 保持一致。

编译成功后在 `build/` 下生成 `custom_opp_*.run` 安装包。

## 部署

```bash
# 安装算子包（默认安装到 $ASCEND_OPP_PATH 下）
./build/custom_opp_*.run
# 或指定安装目录
./build/custom_opp_*.run --install-path=/usr/local/Ascend/cann/opp
# 或直接使用脚本（等效，自动加载环境配置）
./scripts/install_op.sh

# 安装后算子位于 $ASCEND_OPP_PATH/vendors/customize/
# 设置单算子 API 库路径
export LD_LIBRARY_PATH=$ASCEND_OPP_PATH/vendors/customize/op_api/lib:$LD_LIBRARY_PATH
```

## 单元测试

```bash
# 方式一：直接使用脚本（项目根目录下，自动加载环境配置）
./scripts/run_ut.sh

# 方式二：手动编译运行
cd ut
mkdir -p build && cd build
cmake .. && make
./test_gcd123
```

测试用例覆盖：

| 用例 | 验证点 |
|------|--------|
| 同形状 `[1,2,3,4] x [1,2,3,4]` | 基本逐元素 GCD 正确性 |
| Broadcast `[2,1,3,4] x [1,5,1,4] -> [2,5,3,4]` | 广播映射与输出 Shape |
| 含零 `[1,1,2,4]` | `GCD(0, x) = x`、`GCD(0, 0) = 0` |
| 含负数 `[1,1,1,6]` | 负数取绝对值 |

## 设计要点

### Broadcast 映射

输出元素 4 维坐标 `(i4, i3, i2, i1)` 对应输入坐标：

```
输入坐标[d] = 输出坐标[d] % 输入Shape[d]
```

Kernel 对输出线性索引区间逐元素展开 4D 坐标、做取模映射后计算，天然支持任意合法的 4 维广播组合。

### 数据调度（Tiling）

- Host 侧 `TilingFunc` 将输出元素总数按核均分：`coreNum = min(totalNum, 8)`，`blockDim = ceil(totalNum / coreNum)`；
- Kernel 侧每个核负责一段连续的输出线性索引区间 `[blockIdx * blockDim, min(blockIdx * blockDim + blockDim, totalNum))`，最后一个核处理余数；
- 不使用 workspace。

### 性能说明

当前实现以正确性与可解释性优先，采用逐元素 GM 直接读写。如需提升大数据量下的吞吐，可改造为：
按最内维（`N1`）分块，利用 `DataCopy` 将连续的 self/other 块搬入 UB 计算后再写回（需保证 256 字节对齐），并用双缓冲流水隐藏搬运延迟。

## 版本适配说明

- **CANN 7.x**：Tiling 数据需用 `BEGIN_TILING_DATA_DEF(TilingData) / TILING_DATA_FIELD_DEF(...) / END_TILING_DATA_DEF` + `REGISTER_TILING_DATA_CLASS(Gcd123, TilingData)` 宏定义，Host 侧核数设置用 `context->SetBlockDim(...)`，头文件包含 `register/op_def_register.h`，工程 cmake 改用 `msopgen` 生成的模板。
- **不同 CANN 8.x 小版本**：若 `ut/test_gcd123.cpp` 中 `aclnnGcd123GetWorkspaceSize` 的签名与生成的 `aclnnGcd123.h` 不一致（如 executor 参数形式），按实际头文件调整调用即可，算子本体的 op_host / op_kernel 代码不受影响。
- **图模式**：`InferShape` / `InferDataType` 仅在入图（GE 图）场景被框架调用；aclnn 单算子调用不依赖它们。若所用版本的 `gert::Shape` 接口与 `SetDim` 不同，仅需修改 `InferShape` 函数体。
