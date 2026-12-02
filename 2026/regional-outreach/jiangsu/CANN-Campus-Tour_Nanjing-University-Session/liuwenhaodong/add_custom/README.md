# add_custom 算子工程（Ascend C）

## 一、算子功能

**add_custom** 算子（算子类型 `AddCustom`）对两个输入张量 x、y 执行逐元素加法，返回结果张量 z：

```
z = x + y
```

| 项目 | 说明 |
| --- | --- |
| 输入 x | 2 维张量，shape `[N2, N1]`，dtype `float16`，format `ND` |
| 输入 y | 与 x 同 shape / dtype / format |
| 输出 z | 2 维张量，shape / dtype / format 与 x 一致，`z[i] = x[i] + y[i]` |
| 编程语言 | Ascend C（AI Core） |
| 调用方式 | aclnn 单算子 API |

## 二、工程结构

```
.
├── CMakeLists.txt          # 顶层构建配置（声明算子包，包含 op_host / op_kernel）
├── build.sh                # 构建入口脚本
├── README.md               # 本文档
├── op_host/                # Host 侧实现与 tiling 文件
│   ├── CMakeLists.txt      # Host 侧构建配置（aclnn 代码生成、Tiling 库编译）
│   ├── add_custom.cpp      # 算子原型注册、shape/dtype 推导、Tiling 实现
│   └── add_custom_tiling.h # Tiling 数据结构定义（Host 与 Kernel 共用）
├── op_kernel/              # Kernel 侧实现
│   ├── CMakeLists.txt      # Kernel 侧构建配置（核函数编译）
│   └── add_custom.cpp      # Ascend C 核函数实现（CopyIn / Compute / CopyOut 流水）
└── scripts/                # 辅助脚本与验证脚本
    ├── clean.sh            # 清理构建产物
    ├── run_verify.sh       # 验证入口：编译并运行端到端验证程序
    └── verify.cpp          # 端到端验证程序（aclnn 调用 + 结果比对）
```

## 三、适用环境

| 项目 | 要求 |
| --- | --- |
| CANN 软件 | CANN 8.5.0 及以上（依赖 CANN 软件包提供的 `npu_op_*` CMake modules，aclnn 简易算子工程化开发方式） |
| 操作系统 | Linux（推荐 Ubuntu 20.04 / 22.04） |
| 硬件 | Atlas A2 训练/推理系列、Atlas 200I/500 A2 等昇腾 AI 处理器产品 |
| 构建目标 | 默认 `ascend910b`，更换处理器见 6.3 节 |
| 编译工具 | CMake >= 3.19、GCC/G++ >= 7.5、Python 3、Make |

## 四、编译

```bash
# 1. 加载 CANN 环境变量（路径以实际 CANN 安装路径为准）
source /usr/local/Ascend/cann/set_env.sh

# 2. 构建（默认目标 ascend910b）
bash build.sh
```

也可通过环境变量指定 CANN 路径与目标 AI 处理器：

```bash
ASCEND_HOME_PATH=/path/to/cann SOC_VERSION=ascend910b bash build.sh
```

构建成功后在 `build/` 目录下生成 `.run` 格式的算子安装包（如 `custom_opp_ubuntu_x86_64.run`）。

### 部署算子包

```bash
# 1. 安装算子包到 CANN 目录（默认 $ASCEND_OPP_PATH/vendors/customize/）
./build/custom_opp_ubuntu_x86_64.run

# 2. 将单算子 API 库加入动态库搜索路径
export LD_LIBRARY_PATH=$ASCEND_OPP_PATH/vendors/customize/op_api/lib:$LD_LIBRARY_PATH
```

部署后目录结构：

```
vendors/customize
├── op_api        # 单算子 API 头文件和动态库（aclnn_*.h、libcust_opapi.so）
├── op_impl       # 核函数二进制（.o）和 Tiling 动态库
├── scripts       # 算子包维护脚本
└── version.info  # 版本信息
```

## 五、验证方法

在工程根目录执行端到端验证脚本：

```bash
bash scripts/run_verify.sh            # 默认 shape [8, 2048]
bash scripts/run_verify.sh 128 128    # 自定义 shape [N2, N1]
```

脚本流程：

1. 编译 `scripts/verify.cpp`（链接部署产生的 `libcust_opapi.so` 与 CANN 基础库）；
2. 生成 shape 为 `[N2, N1]` 的 float16 输入 x、y，上传到设备；
3. 调用 `aclnnAddCustom` 单算子 API 执行算子；
4. 拷贝输出 z 回 Host，与 CPU 参考结果 `x + y` 逐元素比对。

程序输出 **`test pass`** 表示算子验证通过。

> **数据规模约束**：Kernel 采用固定流水切分（`NUM_BLOCKS=8`、`TILE_NUM=8`、
> `BUFFER_NUM=2`、`STATIC_TILE_LENGTH=128`），输入总元素个数必须等于
> `8 × 8 × 2 × 128 = 16384`，例如 `[8, 2048]`、`[16, 1024]`、`[128, 128]`、`[4, 4096]`。
> 验证失败时可参考：CANN 环境变量是否已加载、算子包是否已正确部署、
> Kernel 侧与 Host 侧切分参数是否配套。

## 六、实现要点

### 6.1 Tiling 参数

Host 侧 Tiling 函数（`op_host/add_custom.cpp` 中的 `optiling::TilingFunc`）
填充 `AddCustomTilingData`（定义于 `op_host/add_custom_tiling.h`），
Kernel 侧通过 `GET_TILING_DATA` 读取：

| 字段 | 含义 | 取值 |
| --- | --- | --- |
| `totalLength` | 总计算数据量（元素个数，= N2 × N1） | 由输入 shape 决定 |
| `tileNum` | 每个核上总数据分块数量 | 8 |

参与计算的 AI 核数量通过 `SetSimdNumBlocks(NUM_BLOCKS)` 设置为 8。
Tiling 函数中同时对输入做了 2 维 shape 校验与 x/y shape 一致性校验。

### 6.2 Kernel 流水

`op_kernel/add_custom.cpp` 实现 CopyIn → Compute → CopyOut 三级流水，
通过 `SetFlag` / `WaitFlag` 硬件事件同步，使 MTE2（搬入）、VEC（计算）、
MTE3（搬出）三单元重叠执行：

1. **CopyIn**：MTE2 将本核 x / y 数据从 Global Memory 搬运到 Local Memory；
2. **Compute**：VEC 单元执行逐元素加法（`AscendC::Add`）；
3. **CopyOut**：MTE3 将计算结果从 Local Memory 写回 Global Memory。

### 6.3 自定义

- **更换目标 AI 处理器**：同步修改 `op_host/add_custom.cpp` 中的 `AddConfig`
  与 `CMakeLists.txt` 中的 `ASCEND_SOC_SERIES`（或 `build.sh` 的 `SOC_VERSION` 环境变量），
  例如 `ascend310b`；
- **调整数据规模**：修改 `op_host/add_custom.cpp` 的 `NUM_BLOCKS` / `TILE_NUM`
  与 `op_kernel/add_custom.cpp` 的 `BUFFER_NUM` / `STATIC_TILE_LENGTH`，
  并保证输入总元素个数等于四者之积，同时同步修改 `scripts/verify.cpp` 中的对应常量；
- **清理构建产物**：`bash scripts/clean.sh`。
