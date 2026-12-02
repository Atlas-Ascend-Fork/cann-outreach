# AddCustom（add_custom）算子开发工程

## 1. 算子概述

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom`（CANN 算子类型为大驼峰 `AddCustom`，核函数名/实现文件名为其小写下划线形式 `add_custom`） |
| 功能 | 对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z` |
| 数学公式 | `z = x + y` |
| 输入 | `x`、`y`（必选），2 维（如 `[N2, N1]`） |
| 输出 | `z`（必选），与 `x` 同形状 |
| 数据类型 | `float16` |
| 数据格式 | `ND` |
| 开发框架 | Ascend C |

> **命名规则说明**：CANN 自定义算子要求算子类型采用大驼峰命名（`AddCustom`），
> 框架按"算子类型转小写下划线"的规则匹配核函数入口名与实现文件名
> （`AddCustom` → `add_custom`），三者必须保持一致。

## 2. 工程目录结构

```
add_custom
├── build.sh                    # 编译入口脚本
├── CMakeLists.txt              # 顶层构建配置（声明算子包）
├── add_custom.json             # 算子原型定义（供 msopgen 生成工程骨架，可选）
├── README.md                   # 本文档
├── op_host                     # Host 侧实现
│   ├── CMakeLists.txt          # Host 侧构建（生成 aclnn 代码 + 编译动态库）
│   └── add_custom.cpp          # 算子原型注册、Shape/数据类型推导、Tiling 实现
├── op_kernel                   # Kernel 侧实现（Ascend C）
│   ├── CMakeLists.txt          # Kernel 侧构建（编译核函数）
│   ├── add_custom.cpp          # 核函数实现（双缓冲流水 + Add 逐元素加法）
│   └── add_custom_tiling.h     # TilingData 数据结构（Host/Kernel 共享）
```

## 3. 实现方案

### 3.1 Kernel 侧（`op_kernel/add_custom.cpp`）

1. **数据切分**：总数据量按 `SetSimdNumBlocks` 指定的块数均分，
   每个 AI Core（block）负责等长一段：`blockLength = totalLength / GetBlockNum()`，
   通过 `GetBlockIdx()` 偏移各自处理自己的数据段，核间无通信。
2. **双缓冲流水**：每个 block 内部将数据段切分为 `STATIC_TILE_LENGTH = 128` 元素的分块，
   使用 `SetFlag` / `WaitFlag` 管理 MTE2（GM→UB 搬运）、V（矢量计算）、MTE3（UB→GM 回写）
   三类硬件队列之间的同步，使数据搬运与计算重叠执行。
3. **计算**：调用 Ascend C 高阶 API `Add(zLocal, xLocal, yLocal, tileLength)` 完成 `z = x + y`。
4. `DTYPE_X / DTYPE_Y / DTYPE_Z` 由构建时根据 Host 侧原型注册的数据类型（float16）自动生成。

### 3.2 Host 侧（`op_host/add_custom.cpp`）

- **原型注册**（`ops` 命名空间）：`OpDef` 定义输入 `x`、`y` 与输出 `z`（float16 / ND），
  通过 `OP_ADD(AddCustom)` 完成注册。
- **Shape 推导**（`ge::InferShape`）：校验 `x`、`y` 形状一致，输出 `z` 与 `x` 同 shape。
- **数据类型推导**（`ge::InferDataType`）：输出与输入一致（float16）。
- **Tiling 实现**（`optiling::TilingFunc`）：计算总数据量 `totalLength` 与分块数 `tileNum`，
  写入 `AddCustomTilingData` 传给 Kernel；指定参与计算的块数 `SetSimdNumBlocks(8)`。

### 3.3 数据规模约束

Kernel 侧断言要求分块长度与模板参数严格一致，因此数据总规模必须满足：

```
totalLength = NUM_BLOCKS * TILE_NUM * BUFFER_NUM * STATIC_TILE_LENGTH
            =      8      *    8     *      2      *        128
            = 16384（元素个数）
```

调用算子时输入 shape 可取 `[8, 2048]`（8 × 2048 = 16384）。
如需支持其他规模，请同步修改以下常量并保证整除关系：

| 常量 | 位置 | 默认值 |
| --- | --- | --- |
| `NUM_BLOCKS` | `op_host/add_custom.cpp` | 8 |
| `TILE_NUM` | `op_host/add_custom.cpp` | 8 |
| `BUFFER_NUM` | `op_kernel/add_custom.cpp` | 2 |
| `STATIC_TILE_LENGTH` | `op_kernel/add_custom.cpp` | 128 |

## 4. 环境要求

- 已安装昇腾 AI 处理器（Atlas A2 训练/推理系列、Atlas 推理系列等）及对应驱动固件；
- 已安装 CANN 软件包（建议 CANN 8.2 及以上，依赖 `npu_op_*` CMake modules），
  每个新终端先加载环境变量：

```bash
source /usr/local/Ascend/cann/set_env.sh
```

- CMake ≥ 3.19、GCC/G++ ≥ 7.5、Python（与所用 CANN 版本要求一致）、Make。

## 5. 编译部署

### 5.1 配置构建目标

1. 将 `CMakeLists.txt` 顶层的 `ASCEND_SOC_SERIES "ascendxxx"` 替换为实际 AI 处理器型号；
2. 将 `op_host/add_custom.cpp` 中 `AddConfig("ascendxxx")` 替换为相同型号
   （常见取值：`Ascend310P`、`Ascend910B1`、`Ascend910B3`、`Ascend910C` 等，
   可通过 `npu-smi info` 查看 Name 后加 `Ascend` 前缀得到）。

### 5.2 编译

```bash
cd add_custom
./build.sh          # 首次运行可先执行 bash build.sh 或 chmod +x build.sh
```

`build.sh` 内部执行的就是以下两条命令（也可手动执行）：

```bash
cmake -S . -B build
cmake --build build --target binary package --parallel 8
```

编译产物输出在 `build/` 目录，包含 `.run` 格式的算子安装包。

### 5.3 部署

```bash
./build/custom_opp_*.run
```

安装完成后，算子库部署到 `$ASCEND_OPP_PATH/vendors/customize/`：

```
customize
├── op_api        # aclnn 单算子 API 头文件（aclnn_add_custom.h）与动态库（libcust_opapi.so）
├── op_impl       # 核函数二进制（.o）与 Tiling 动态库
├── scripts
└── version.info
```

设置单算子 API 库路径：

```bash
export LD_LIBRARY_PATH=/usr/local/Ascend/cann/opp/vendors/customize/op_api/lib/:${LD_LIBRARY_PATH}
```

## 6. 附：使用 msopgen 生成工程骨架（可选方式）

除手写 CMake 外，也可用 CANN 提供的 `msopgen` 工具基于 `add_custom.json` 生成工程骨架，
再将本工程的 `op_host/add_custom.cpp`、`op_kernel/add_custom.cpp`、`op_kernel/add_custom_tiling.h`
覆盖到生成的 `AddCustom/` 工程中：

```bash
# 生成简易（aclnn）自定义算子工程
${INSTALL_DIR}/python/site-packages/bin/msopgen gen \
    -i add_custom.json \
    -c ai_core-<soc_version> \
    -lan cpp \
    -out ./AddCustom \
    -f aclnn

# 进入生成的工程目录后编译
cd AddCustom && ./build.sh
```

其中 `${INSTALL_DIR}` 为 CANN 软件包安装路径（如 `/usr/local/Ascend/ascend-toolkit/latest`），
`<soc_version>` 为实际 AI 处理器型号。
