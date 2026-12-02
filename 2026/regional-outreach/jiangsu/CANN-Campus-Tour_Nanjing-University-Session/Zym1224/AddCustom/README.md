# add_custom 自定义算子（Ascend C）

基于 Ascend C 编程语言的自定义算子工程，实现两个 float16 输入张量的逐元素相加。

## 1. 算子定义

| 项目 | 说明 |
|------|------|
| 算子名称 | add_custom（注册名 `AddCustom`，核函数入口 `add_custom`） |
| 功能 | 对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z` |
| 数学公式 | `z = x + y` |
| 输入 | `x`：float16，ND，2 维 `[N2, N1]`；`y`：float16，ND，2 维 `[N2, N1]` |
| 输出 | `z`：float16，ND，2 维 `[N2, N1]`（与 `x` 同形状） |
| 实现语言 | Ascend C |

## 2. 工程结构

```
AddCustom
├── CMakeLists.txt            // 工程顶层：声明算子包，添加 op_host / op_kernel 子目录
├── build.sh                  // 编译/部署脚本（支持在线编译模式）
├── op_host                   // Host 侧实现
│   ├── CMakeLists.txt        // 生成 aclnn 调用代码，编译 Host 侧库
│   └── add_custom.cpp        // 算子原型注册（OpDef）、Tiling、形状/类型推导
└── op_kernel                 // 核函数（Kernel）侧实现
    ├── CMakeLists.txt        // 编译核函数
    ├── add_custom.cpp        // Ascend C 核函数（z = x + y）
    └── add_custom_tiling.h   // Tiling 数据结构定义（Host/Kernel 共享）

AddCustomTest                 // aclnn 单算子 API 调用验证工程
├── CMakeLists.txt
├── main.cpp                  // 端到端验证：x+y 逐元素校验，输出 test pass
└── verify.sh                 // 验证脚本：编译并运行验证工程
```

## 3. 实现要点

- **Kernel 侧**（`op_kernel/add_custom.cpp`）：
  - 采用 MTE2（GM→UB 搬入）/ Vector（`AscendC::Add` 计算）/ MTE3（UB→GM 搬出）三流水，
    通过 `SetFlag`/`WaitFlag` 事件流做双缓冲（`BUFFER_NUM = 2`）流水同步；
  - 数据按 Core 均分（`NUM_BLOCKS = 8`），每 Core 分块计算（`TILE_NUM = 8`，
    编译期分块长度 `STATIC_TILE_LENGTH = 128` 元素）。
- **Host 侧**（`op_host/add_custom.cpp`）：
  - `TilingFunc` 计算 `totalLength = N2 * N1` 与 `tileNum`，并设置 Core 数；
  - `InferShape`：输出 shape = 输入 shape；`InferDataType`：输出 dtype = 输入 dtype；
  - `OpDef` 注册输入 `x`、`y` 与输出 `z`，数据类型 `DT_FLOAT16`、格式 `FORMAT_ND`。

## 4. 形状约束

Kernel 的 Tiling 为静态配置，输入总元素数 `N2 * N1` 必须满足：

```
N2 * N1 = NUM_BLOCKS × TILE_NUM × BUFFER_NUM × STATIC_TILE_LENGTH
        = 8 × 8 × 2 × 128 = 16384
```

例如 `[8, 2048]`、`[16, 1024]` 等满足 `N2 * N1 = 16384` 的 2 维形状均可。
如需支持任意形状，请调整 Tiling 参数或为 Kernel 增加尾数处理（Tail）。

## 5. 编译与部署

> 环境：已安装 CANN 的 Linux 环境。`build.sh` 会自动探测并加载 CANN 环境变量
>（`/usr/local/Ascend/ascend-toolkit/set_env.sh` 或 `/usr/local/Ascend/cann/set_env.sh`）。
>
> **注意**：`ascendxxx` 为占位符，请在以下两处替换为实际的 AI 处理器系列
>（可通过 `npu-smi info` 查询，如 `Ascend910B`），两处必须保持一致：
> 1. `CMakeLists.txt` 中的 `ASCEND_SOC_SERIES`（`build.sh` 默认按 `Ascend910B` 传入）
> 2. `op_host/add_custom.cpp` 中的 `AddConfig("ascendxxx")`

### 5.1 使用 build.sh（推荐）

```bash
cd AddCustom
./build.sh                  # 完整发布：源码 + 二进制均打包
./build.sh source           # 源码发布（在线编译）：kernel 不预编译，保留源码 *.cpp
./build.sh binary           # 二进制发布：kernel 编译为 .o，可直接调用
./build.sh deploy           # 部署 build 目录下的算子包
./build.sh deploy /path     # 部署到指定路径
./build.sh clean            # 清理构建产物
```

两种发布方式的区别：

| 模式 | CMake 开关 | 产物 | 适用场景 |
|------|-----------|------|----------|
| `source`（在线编译） | `ENABLE_SOURCE_PACKAGE=True -DENABLE_BINARY_PACKAGE=False` | 仅 kernel 源码 `*.cpp` | 算子**在线编译**、ATC 模型转换入图 |
| `binary`（离线编译） | `ENABLE_SOURCE_PACKAGE=False -DENABLE_BINARY_PACKAGE=True` | kernel 二进制 `*.o` + json | aclnn 单算子 API、PyTorch、动态网络直接调用 |
| 默认（`all`） | 两者均开启 | 源码 + 二进制 | 兼容所有场景 |

构建目标与厂商名可用环境变量覆盖：

```bash
ASCEND_SOC_SERIES=Ascend910B VENDOR_NAME=customize ./build.sh source
```

### 5.2 手动编译（等价命令）

```bash
cd AddCustom
cmake -S . -B build -DASCEND_SOC_SERIES=Ascend910B -Dvendor_name=customize
cmake --build build --target binary package --parallel 8

# 部署算子包
./build/custom_opp_*.run

# 设置单算子 API 库路径
export LD_LIBRARY_PATH=$ASCEND_OPP_PATH/vendors/customize/op_api/lib/:${LD_LIBRARY_PATH}
```

部署完成后算子库位于 `$ASCEND_OPP_PATH/vendors/customize/`。

## 6. 调用验证

```bash
cd AddCustomTest
./verify.sh                 # 自动编译验证工程 + 运行 + 校验输出
./verify.sh rebuild         # 先清理 build 目录再编译运行
```

脚本会：检查 CANN 环境与算子 API 头文件（`aclnn_add_custom.h`）→ 编译验证工程 →
运行 `execute_add_op` → 校验输出包含 `test pass`。

验证成功标志：程序输出 **`test pass`**（`z = x + y` 逐元素校验通过），脚本退出码为 0。

> 注意：aclnn 单算子 API 直接调用需要 **二进制发布**（`./build.sh binary`）；
> `source` 模式（在线编译）适用于入图/ATC 场景。

## 7. 一键流程示例

```bash
# 在线编译（源码发布）：编译 -> 部署
cd AddCustom
./build.sh source
./build.sh deploy

# 端到端验证（需二进制发布）
./build.sh binary
./build.sh deploy
cd ../AddCustomTest
./verify.sh
```
