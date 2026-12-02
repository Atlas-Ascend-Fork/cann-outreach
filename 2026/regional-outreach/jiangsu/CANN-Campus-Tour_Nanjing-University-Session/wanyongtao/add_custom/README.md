# add_custom 自定义算子工程

基于 Ascend C 编程语言实现的逐元素加法自定义算子（AddCustom），采用 CANN aclnn 工程化算子开发流程组织。

## 1. 算子功能

对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`：

```
z = x + y      （z[i] = x[i] + y[i]）
```

| 项目 | 说明 |
| ---- | ---- |
| 算子名称 | add_custom（算子类型 AddCustom） |
| 输入 | x、y：float16 张量，Shape 为 2 维 `[N2, N1]`，数据格式 ND |
| 输出 | z：float16 张量，Shape 为 `[N2, N1]`，数据格式 ND |
| 数据类型 | float16 |
| 数据格式 | ND |

元素总数支持范围：`1 ≤ N2 × N1 ≤ 262144`（由 Tiling 策略 `NUM_BLOCKS × TILE_NUM × MAX_TILE_LENGTH = 8 × 8 × 4096` 决定），例如 `[8, 2048]`、`[32, 8192]`、`[2, 65536]` 等。任意元素总数均可正确处理（尾块经 DataCopyPad 非对齐搬运处理）。

## 2. 适用环境

| 依赖 | 要求 |
| ---- | ---- |
| 操作系统 | Linux（aarch64 或 x86_64） |
| CANN | CANN 8.5 及以上版本 Toolkit（提供 ASC CMake modules 与 `npu_op_*` 接口） |
| AI 处理器 | 默认构建目标 `ascend910b`（Atlas A2 系列），可按第 5 节说明切换 |
| 编译工具 | CMake ≥ 3.19、GCC/G++ ≥ 7.5、Make、Python3 |
| 驱动固件 | 与 CANN 版本配套的 NPU 驱动与固件 |

## 3. 工程目录

```
add_custom/
├── op_host/                        # Host 侧实现
│   ├── add_custom.cpp              # 算子原型注册、InferShape/InferDataType、Tiling 实现
│   └── CMakeLists.txt              # Host 侧构建配置（Tiling 库、aclnn 库）
├── op_kernel/                      # Kernel 侧实现
│   ├── add_custom.cpp              # Ascend C 核函数实现
│   ├── add_custom_tiling.h         # Host/Kernel 共享 TilingData 结构体定义
│   └── CMakeLists.txt              # Kernel 侧构建配置
├── scripts/                        # 测试与验证脚本
│   ├── test_aclnn_add_custom.cpp   # aclnn 单算子 API 调用验证程序
│   ├── CMakeLists.txt              # 验证程序构建配置
│   └── run_test.sh                 # 验证运行脚本
├── build.sh                        # 构建入口脚本
├── CMakeLists.txt                  # 顶层构建配置
└── README.md                       # 本文件
```

## 4. 编译命令

在工程根目录执行：

```bash
# 加载 CANN 环境变量（路径按实际安装位置调整）
source /usr/local/Ascend/cann/set_env.sh

# 编译（生成 build/custom_opp_*.run 自定义算子安装包）
bash build.sh
```

或手动分步执行：

```bash
cmake -S . -B build
cmake --build build --target binary package --parallel 8
```

编译成功后在 `build/` 目录生成自定义算子安装包 `custom_opp_*.run`。

## 5. 部署

```bash
# 安装自定义算子包（部署到 $ASCEND_OPP_PATH/vendors/customize/）
./build/custom_opp_*.run

# 设置单算子 API 动态库路径
export LD_LIBRARY_PATH=/usr/local/Ascend/cann/opp/vendors/customize/op_api/lib/:${LD_LIBRARY_PATH}
```

### 切换目标芯片

如需在其他系列（如 Atlas 200I/500 A2、Ascend 950 等）编译，需同步修改两处配置：

1. 顶层 `CMakeLists.txt` 中 `ASCEND_SOC_SERIES` 的默认值（或在 `bash build.sh` 后追加 `-DASCEND_SOC_SERIES=<目标>`）；
2. `op_host/add_custom.cpp` 中 `AddConfig("...")` 的取值。

## 6. 验证方法

前提：算子已完成编译并部署（第 4、5 节）。

```bash
bash scripts/run_test.sh
```

脚本会编译 `scripts/test_aclnn_add_custom.cpp` 并运行。验证程序通过 aclnn 两段式接口（`aclnnAddCustomGetWorkspaceSize` + `aclnnAddCustom`）调用算子，对 `[8, 2048]` 的 float16 输入执行加法，并与 CPU 参考结果逐元素比对。

输出以下信息表示验证通过：

```
test pass
```

如需更换测试 Shape，修改 `scripts/test_aclnn_add_custom.cpp` 中 `shape` 即可（保持 2 维且元素总数不超过 262144）。

## 7. 实现说明

- **Tiling 切分**：Host 侧按一维总元素数将数据切分到 8 个 Block（`SetSimdNumBlocks(8)`），每个 Block 内部再分为 8 个 tile 循环处理；`tileLength` 按 16 元素（32 字节，即一个 DataBlock）向上对齐。
- **尾块处理**：每个 Block 的最后一个 tile 长度可能非 32 字节对齐，此时使用 `DataCopyPad` 完成非对齐搬运：GM→UB 搬入时右侧补零，UB→GM 写回时仅写回有效字节（dummy 数据自动丢弃），保证任意 2 维 Shape 结果正确且不越界。
- **流水同步**：Kernel 侧通过 `SetFlag`/`WaitFlag`（`MTE2`→`V`→`MTE3`）实现搬运与计算的流水同步。
- **TilingData**：定义于 `op_kernel/add_custom_tiling.h`（标准 C++ 结构体），Host 侧 `TilingFunc` 写入、Kernel 侧经 `GET_TILING_DATA` 读取。
