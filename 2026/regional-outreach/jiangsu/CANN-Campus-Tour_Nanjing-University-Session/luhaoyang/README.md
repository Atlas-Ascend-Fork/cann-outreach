# add_custom 自定义算子（Ascend C）

## 1. 算子功能

`add_custom` 是一个使用 **Ascend C** 编程语言实现的逐元素加法算子，对两个输入张量 `x`、`y` 逐元素相加，得到输出张量 `z`：

**数学公式**：`z = x + y`

| 项目 | 说明 |
| --- | --- |
| 算子类型（OpType） | `AddCustom`（核函数名 `add_custom`） |
| 输入 x | 2D 张量，shape `[N2, N1]`，数据类型 `float16`，数据格式 `ND` |
| 输入 y | 2D 张量，shape `[N2, N1]`，数据类型 `float16`，数据格式 `ND` |
| 输出 z | 2D 张量，shape `[N2, N1]`，数据类型 `float16`，数据格式 `ND` |
| 约束 | x、y 形状必须一致；总元素数 `N2 * N1` 须为 **2048 的整数倍**（如 `[8, 2048]`、`[16, 1024]`、`[4, 4096]`） |

### 处理流程

算子采用 Ascend C 向量编程范式，数据通路为：

```
GM (x, y) --MTE2--> UB --Vector Add--> UB --MTE3--> GM (z)
```

- **CopyIn**：`AscendC::DataCopy` 将 GM 上的 x、y 搬入片上统一缓冲区 UB；
- **Compute**：`AscendC::Add` 向量双目指令完成逐元素加法；
- **CopyOut**：`AscendC::DataCopy` 将 UB 上的结果搬回 GM；
- **流水同步**：通过 `SetFlag` / `WaitFlag` 在搬运与计算之间插入同步事件（正向 MTE2_V、V_MTE3，反向 V_MTE2、MTE3_V），实现多级流水；
- **Tiling**：Host 侧将总数据量均匀划分给 `NUM_BLOCKS = 8` 个 AI Core，每核内部以 `STATIC_TILE_LENGTH = 128` 个元素为块、`BUFFER_NUM = 2` 路流水迭代处理。

## 2. 工程结构

```
add_custom/
├── build.sh                        # 构建入口脚本
├── CMakeLists.txt                  # 顶层构建配置（定义算子包）
├── README.md                       # 本文档
├── op_host/                        # Host 侧实现
│   ├── CMakeLists.txt              # Host 侧构建配置（Tiling 库、aclnn 调用库）
│   ├── add_custom.cpp              # 算子原型注册、InferShape/InferDataType、Tiling 实现
│   └── add_custom_tiling.h         # Tiling 数据结构定义（Host 与 Kernel 共用）
├── op_kernel/                      # Kernel 侧实现
│   ├── CMakeLists.txt              # Kernel 侧构建配置
│   └── add_custom.cpp              # Ascend C 核函数实现（z = x + y）
└── scripts/                        # 辅助脚本及测试/验证脚本
    ├── run_test.sh                 # 测试入口脚本（一键编译并运行测试）
    └── test_add_custom/
        ├── CMakeLists.txt          # 测试程序构建配置
        └── main.cpp                # 测试程序（aclnn 调用 + golden 逐元素比对）
```

## 3. 适用环境

| 项目 | 要求 |
| --- | --- |
| 操作系统 | Linux x86_64 / aarch64（Ubuntu、CentOS 等） |
| CANN | 8.5.0 及以上（需提供 `npu_op_*` CMake 接口），且已 source CANN 环境（`ASCEND_HOME_PATH` 已设置） |
| 硬件 | Atlas A2 系列（910B / 910 等）；默认构建目标 `ascend910b`，按实际硬件替换 |
| cmake | 3.19 及以上 |
| 编译器 | CANN 自带 C++ 编译器（Host 侧）与毕昇编译器（Kernel 侧，由 CMake 自动调用），无需单独安装 |

> 说明：构建目标系列名以所安装 CANN 版本支持的范围为准。更换目标时，需**同时**修改顶层 `CMakeLists.txt` 的 `ASCEND_SOC_SERIES` 与 `op_host/add_custom.cpp` 中的 `AddConfig(...)`，保持两处一致。

## 4. 编译

### 4.1 构建算子包

```bash
# 1. 加载 CANN 环境（路径以实际安装位置为准）
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 2. 进入工程根目录
cd add_custom

# 3. 一键构建（默认目标 ascend910b）
./build.sh
# 其他用法:
#   ./build.sh -t ascend910b   # 指定构建目标
#   ./build.sh -c              # 清理 build/ 后重新构建
```

等价的手动命令：

```bash
cmake -S . -B build -DASCEND_SOC_SERIES=ascend910b
cmake --build build --target binary package --parallel 8
```

构建成功后，`build/` 目录下生成算子安装包：

```
build/custom_opp_*.run
```

### 4.2 安装算子包

```bash
./build/custom_opp_*.run
```

算子安装到 `$ASCEND_OPP_PATH/vendors/customize/` 下：

```
customize/
├── op_api        # 单算子 API 头文件与动态库（aclnn_add_custom.h、libcust_opapi.so 等）
├── op_impl       # 核函数二进制（.o）与 Tiling 动态库
├── scripts       # 算子包维护脚本
└── version.info  # 版本信息
```

设置单算子 API 库搜索路径（后续运行测试/应用程序时需要）：

```bash
export LD_LIBRARY_PATH=$ASCEND_OPP_PATH/vendors/customize/op_api/lib:${LD_LIBRARY_PATH}
```

## 5. 验证

### 5.1 一键测试（推荐）

```bash
# 前置条件: 算子包已构建并安装（见第 4 节）
bash scripts/run_test.sh
```

脚本会自动完成：设置 `LD_LIBRARY_PATH` → 编译 `scripts/test_add_custom/` 下的测试程序 → 运行测试。

### 5.2 手动编译并运行测试

```bash
export LD_LIBRARY_PATH=$ASCEND_OPP_PATH/vendors/customize/op_api/lib:${LD_LIBRARY_PATH}
cmake -S scripts/test_add_custom -B scripts/test_add_custom/build \
      -DCANN_INSTALL_PREFIX=${ASCEND_HOME_PATH}
cmake --build scripts/test_add_custom/build --parallel 8
./scripts/test_add_custom/build/output/execute_add_op
```

### 5.3 测试内容与判定标准

测试程序 `scripts/test_add_custom/main.cpp` 的流程：

1. 初始化 ACL 运行时（`aclInit`、`aclrtSetDevice(0)`）；
2. 生成 shape `[8, 2048]` 的 float16 测试数据 x、y（取值均为 0.5 的整数倍，float16 下精确可表示，其和亦精确可表示）；
3. 通过 `aclrtMemcpy` 将 x、y 拷入设备内存；
4. 调用 `aclnnAddCustomGetWorkspaceSize` + `aclnnAddCustom` 在 AI 处理器上执行算子；
5. 将输出 z 拷回 Host，与 golden（`x + y`）**逐元素严格比对**；
6. 判定：全部元素一致 → 输出 `[PASS]`，返回码 0；否则输出前 8 处失配的索引与期望/实际值 → 输出 `[FAIL]`，返回码 1。

## 6. 参数说明与调整

| 参数 | 位置 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `NUM_BLOCKS` | `op_host/add_custom.cpp` | 8 | 参与计算的 AI Core 数，不能超过目标卡核数（910B 为 24 核） |
| `STATIC_TILE_LENGTH` | `op_host` 与 `op_kernel` | 128 | 每核单块处理元素个数（half 元素），两侧必须一致 |
| `BUFFER_NUM` | `op_host` 与 `op_kernel` | 2 | Kernel 侧流水缓冲路数，两侧必须一致 |
| `tileNum` | Host 侧 Tiling 计算得出 | — | 单核分块数 = `(totalLength / NUM_BLOCKS) / (BUFFER_NUM * STATIC_TILE_LENGTH)` |

**支持的 shape**：总元素数须为 `NUM_BLOCKS * BUFFER_NUM * STATIC_TILE_LENGTH = 2048` 的整数倍，例如 `[8, 2048]`（16384）、`[16, 1024]`、`[4, 4096]`、`[2, 8192]`。

**扩展建议**：

- 支持更多 shape：调整 `NUM_BLOCKS` / `STATIC_TILE_LENGTH`（注意两侧一致，且满足向量单元对齐）；
- 支持更多数据类型 / 格式：扩展 `op_host/add_custom.cpp` 中 `ops::AddCustom` 注册列表的 `DataType` / `Format`，Kernel 侧 `DTYPE_X/Y/Z` 会随注册信息自动变化；
- 更换构建目标：同步修改顶层 `CMakeLists.txt` 与 `AddConfig(...)` 两处。
