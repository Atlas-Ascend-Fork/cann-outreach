# add_custom 自定义算子（Ascend C）

使用 Ascend C 编程语言实现的自定义算子：对两个输入张量 `x`、`y` 执行逐元素加法，输出 `z`，即 **`z = x + y`**。

## 1. 算子功能

| 项目 | 说明 |
| --- | --- |
| 算子名称 | add_custom |
| 计算功能 | 逐元素加法：`z = x + y` |
| 输入 | `x`、`y`（形状、类型相同） |
| 输出 | `z`（与输入同形状、同类型） |
| 数据类型 | float16（fp16） |
| 数据格式 | ND |
| Shape | 2 维：`[N2, N1]` |

### 数据规模约束

Kernel 侧采用固定 Tiling 方案，相关常量如下（见 `op_host/add_custom.cpp` 与 `op_kernel/add_custom.cpp`）：

| 常量 | 含义 | 取值 |
| --- | --- | --- |
| `NUM_BLOCKS` | 参与计算的 AICore 数量 | 8 |
| `TILE_NUM` | 每个 AICore 的数据分块数 | 8 |
| `BUFFER_NUM` | 双缓冲数 | 2 |
| `STATIC_TILE_LENGTH` | 单块元素个数 | 128 |

因此输入数据规模需满足：

```text
N2 × N1 = NUM_BLOCKS × TILE_NUM × BUFFER_NUM × STATIC_TILE_LENGTH = 16384
```

常用 shape 例如：`[8, 2048]`、`[16, 1024]`、`[32, 512]`（本工程验证程序使用 `[8, 2048]`）。

## 2. 工程结构

```text
add_custom/
├── CMakeLists.txt              # 顶层构建配置
├── build.sh                    # 构建入口脚本
├── README.md                   # 本文档
├── op_host/                    # Host侧实现
│   ├── CMakeLists.txt          # Host侧构建配置
│   ├── add_custom.cpp          # 算子原型注册、shape/类型推导、Tiling实现
│   └── add_custom_tiling.h     # Tiling数据结构定义（Host与Kernel共享）
├── op_kernel/                  # Kernel侧实现
│   ├── CMakeLists.txt          # Kernel侧构建配置
│   └── add_custom.cpp          # 算子核函数实现（Ascend C）
└── scripts/                    # 辅助脚本及测试验证脚本
    ├── run_test.sh             # 端到端验证脚本（构建+部署+测试）
    └── test_add_custom/        # aclnn单算子API验证程序
        ├── CMakeLists.txt      # 测试程序构建配置
        └── main.cpp            # 测试程序源码
```

## 3. 适用环境

| 项目 | 要求 |
| --- | --- |
| 操作系统 | Linux（如 Ubuntu 20.04/22.04） |
| CANN | 8.5.0 及以上（工程使用 `npu_op_*` 系列 CMake 接口），且有可用的昇腾 NPU 设备 |
| 硬件 | 昇腾 NPU；默认构建目标 `ascend910b3`（Atlas A2 系列） |
| CMake | ≥ 3.19 |
| GCC / G++ | ≥ 7.5 |
| Python | 与所用 CANN 版本的环境要求一致 |

**修改构建目标**：默认构建目标为 `ascend910b3`。若实际芯片不同，请同步修改以下两处并保持一致：

1. `op_host/add_custom.cpp` 中的 `.AddConfig("ascend910b3")`；
2. 顶层 `CMakeLists.txt` 中的 `set(ASCEND_SOC_SERIES "ascend910b3" ...)`。

可通过 `npu-smi info` 查询芯片型号（Name 列取值前加 `Ascend`，如 Name 为 910B3 则取 `Ascend910B3`）。

> 说明：若本地 CANN 版本低于 8.5.0、未提供 `npu_op_*` 系列 CMake 接口，建议升级 CANN，或使用 `msopgen` 工具生成工程骨架后替换算子实现文件。

## 4. 编译命令

先加载 CANN 环境变量（每次打开新终端需重新执行）：

```bash
source /usr/local/Ascend/cann/set_env.sh
```

在工程根目录执行构建入口脚本：

```bash
cd add_custom
./build.sh
```

脚本中的构建步骤等价于以下两条 CMake 命令：

```bash
cmake -S . -B build
cmake --build build --target binary package --parallel 8
```

编译成功后，在 `build` 目录下生成算子安装包 `custom_opp_<目标系统>_<目标架构>.run`（如 `custom_opp_linux_x86_64.run`）。

## 5. 部署算子

```bash
cd add_custom
./build/custom_opp_*.run
export LD_LIBRARY_PATH=/usr/local/Ascend/cann/opp/vendors/customize/op_api/lib/:$LD_LIBRARY_PATH
```

安装后算子部署到 `$ASCEND_OPP_PATH/vendors/customize/` 下，目录结构：

```text
customize/
├── op_api        # 单算子API头文件和动态库（aclnn_add_custom.h、libcust_opapi.so）
├── op_impl       # 核函数二进制（.o）和Tiling动态库
├── scripts       # 算子包维护脚本
└── version.info  # 版本信息
```

## 6. 验证方法

### 方式一：一键端到端验证（推荐）

```bash
source /usr/local/Ascend/cann/set_env.sh
cd add_custom
bash scripts/run_test.sh
```

脚本流程：构建算子 → 部署算子包 → 编译测试程序（`scripts/test_add_custom`）→ 运行测试程序。输出 **`test pass`** 即算子验证通过。

### 方式二：手动分步验证

1. 编译并部署算子（见第 4、5 节）。
2. 编译测试程序：

```bash
cd add_custom
mkdir -p scripts/test_add_custom/build && cd scripts/test_add_custom/build
cmake .. -DCANN_INSTALL_PREFIX=/usr/local/Ascend/cann
make -j
```

3. 运行测试程序（测试 shape 为 `[8, 2048]`，满足第 1 节规模约束）：

```bash
./output/execute_add_op
```

4. 输出 `test pass` 表示验证通过。

### 失败排查

若出现 `test failed`、`ACL Error` 或动态库 `not found` 类错误，依次检查：

1. CANN 环境变量是否已加载（`source /usr/local/Ascend/cann/set_env.sh`）；
2. 算子是否已正确部署（`$ASCEND_OPP_PATH/vendors/customize/` 下应存在 `op_api`、`op_impl`）；
3. `LD_LIBRARY_PATH` 是否包含算子 API 库目录（`.../vendors/customize/op_api/lib/`）；
4. shape 规模是否满足 `N2 × N1 = 16384` 约束；
5. 构建目标（芯片型号）与实际设备是否一致。

## 7. 备注

- 交付目录仅包含源码与脚本；`build/`、`scripts/test_add_custom/build/`、`output/` 等构建产物在运行时生成，不在交付内容中。
- 本工程开发的算子通过单算子 API（aclnn）方式调用。
