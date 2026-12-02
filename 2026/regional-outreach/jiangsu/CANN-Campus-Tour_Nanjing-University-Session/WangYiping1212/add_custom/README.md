# add_custom 算子（Ascend C 自定义算子）

对两个 float16 二维 ND 张量 `x`、`y` 执行逐元素加法，输出 `z = x + y`。

## 1. 算子规格

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom`（算子类型注册名 `AddCustom`） |
| 功能 | 逐元素加法 `z = x + y` |
| 输入 | `x`、`y`，二维张量 `[N2, N1]` |
| 输出 | `z`，与输入同 shape、同 dtype |
| 数据类型 | `float16` |
| 数据格式 | `ND` |
| 实现框架 | Ascend C（Vector 核函数 + Host 侧 Tiling） |

**约束**：总元素个数 `N2 * N1` 必须为 **16 的整数倍**（MTE2 搬运粒度为 32B = 16 个 float16，Host 侧 Tiling 会做校验）。

## 2. 环境要求

| 工具 | 要求 |
| --- | --- |
| CANN | 8.x（本文按最新 CANN 的 aclnn 工程化开发流程编写，环境变量入口 `/usr/local/Ascend/cann/set_env.sh`） |
| AI 处理器 | 默认构建目标 `ascend910b`（Atlas A2 系列），可按需更换 |
| CMake | ≥ 3.19 |
| GCC / G++ | ≥ 7.5 |
| Python | 与所用 CANN 版本的环境要求一致 |

> 说明：本方案遵循 CANN 8.x 最新的 **Aclnn 算子工程化开发** 流程（OpDef C++ 原型注册 + `npu_op_*` CMake 模块），
> 不使用旧版 `.tde` / `.json` 文件。若你的 CANN 版本仍为 8.0.RC1 且使用 msOpGen 模板，工程骨架可参照 msOpGen 生成，
> 本工程的 `op_host/add_custom.cpp`、`op_kernel/add_custom.cpp`、`op_kernel/add_custom_tiling.h` 三个核心文件可直接复用。

## 3. 工程结构

```
add_custom
├── CMakeLists.txt            // 顶层：声明算子包，配置构建目标
├── op_host                   // Host 侧实现
│   ├── CMakeLists.txt        // 生成 aclnn 调用代码，编译 tiling / aclnn API 库
│   └── add_custom.cpp        // 算子原型注册（OpDef）、Shape/类型推导、Tiling 实现
├── op_kernel                 // 核函数（Kernel）侧实现
│   ├── CMakeLists.txt        // 核函数编译配置
│   ├── add_custom.cpp        // Ascend C 核函数（分核分块 + Vector 加法 + 流水同步）
│   └── add_custom_tiling.h   // 共享 Tiling 数据结构（Host 与 Kernel 共同引用）
├── test                      // 单算子 API（aclnn）验证工程
│   ├── CMakeLists.txt
│   └── main.cpp              // ACL + aclnnAddCustom 调用与结果校验
├── build.sh                  // 一键编译 + 部署脚本
└── README.md
```

## 4. 编译

在安装了 CANN 的 AI 处理器环境中（**本地 Windows 开发机不能直接编译，需到昇腾机器上执行**）：

```bash
# 1. 加载 CANN 环境变量（路径按实际安装位置调整）
source /usr/local/Ascend/cann/set_env.sh

# 2. 配置与编译（SOC 系列可按需替换，如 ascend910、ascend310p3）
cmake -S . -B build -DASCEND_SOC_SERIES=ascend910b
cmake --build build --target binary package --parallel 8
```

或使用一键脚本：

```bash
chmod +x build.sh
./build.sh ascend910b
```

编译成功后，`build/` 目录下生成 `.run` 格式的算子安装包。

## 5. 部署

```bash
# 在算子工程根目录执行
./build/custom_opp_*.run

# 设置单算子 API 库路径
export LD_LIBRARY_PATH=/usr/local/Ascend/cann/opp/vendors/customize/op_api/lib/:${LD_LIBRARY_PATH}
```

安装后算子包位于 `$ASCEND_OPP_PATH/vendors/customize/`：

```
customize
├── op_api        // 单算子 API 头文件和动态库（aclnn_add_custom.h、libcust_opapi.so）
├── op_impl       // 核函数二进制（.o）和 Tiling 动态库
├── scripts       // 算子包维护脚本
└── version.info  // 版本信息
```

## 6. 验证（测试）

`test/` 目录为独立的 aclnn 单算子调用验证工程，包含两个用例：
- `shape=[16, 2048]`（32768 元素，32 个 tile，每核 4 块）——验证多核切分；
- `shape=[1, 1040]`（1040 元素，2 个 tile，末块 16 元素）——验证末尾非整块处理。

```bash
cd test
mkdir -p build && cd build
cmake ../ -DCMAKE_SKIP_RPATH=TRUE
make
cd ..
./output/execute_add_op
```

程序逐元素比对 `z == x + y`，全部用例通过时输出：

```
case shape=[16, 2048]: test pass
case shape=[1, 1040]: test pass
test pass
```

## 7. 实现设计说明

### 7.1 Host 侧 Tiling（`op_host/add_custom.cpp`）

- 二维 ND 张量按一维 `totalLength = N2 * N1` 个元素处理；
- 数据按 `ADD_CUSTOM_TILE_LENGTH = 1024` 元素分块：
  `totalBlockNum = ceil(totalLength / 1024)`；
- 启动 `NUM_BLOCKS = 8` 个 AICore 核，每核领取 `localBlockNum = ceil(totalBlockNum / 8)` 个块
  （按核序号依次领取，最后一个核领取剩余块）；
- 输出 shape/dtype 由 `InferShape` / `InferDataType` 直接跟随输入 `x`。

### 7.2 Kernel 侧核函数（`op_kernel/add_custom.cpp`）

- 各核通过 `AscendC::GetBlockIdx()` / `AscendC::GetBlockNum()` 确定自己的数据段
  （`GlobalTensor::SetGlobalBuffer` 只绑定本核负责的范围）；
- 单核内流水线：**MTE2 搬运输入 → Vector 单元 `Add` 计算 → MTE3 搬运输出**，
  使用 `SetFlag` / `WaitFlag` 硬件事件（`V_MTE2` / `MTE2_V` / `MTE3_V` / `V_MTE3`）完成搬运与计算间的流水同步；
- 末尾不足一个 tile 的数据按实际元素个数搬运与计算（`myLastTileLength`）。

### 7.3 可调参数

| 参数 | 位置 | 说明 |
| --- | --- | --- |
| `ASCEND_SOC_SERIES` | 顶层 `CMakeLists.txt` | 构建目标 AI 处理器系列，需与 `AddConfig("...")` 一致 |
| `AddConfig("ascend910b")` | `op_host/add_custom.cpp` | 算子支持的 AI 处理器系列 |
| `NUM_BLOCKS` | `op_host/add_custom.cpp` | 参与计算的 AICore 核数（8 ~ 物理核数，如 910B 为 20） |
| `ADD_CUSTOM_TILE_LENGTH` | `op_kernel/add_custom_tiling.h` | 每块元素数（须为 16 的整数倍，且 `3 * 元素数 * 2B` 不超过 UB 容量 192KB） |

## 8. 常见问题

| 现象 | 处理 |
| --- | --- |
| 输出 `test failed`、ACL Error 或动态库 `not found` | 检查 CANN 环境变量是否已加载、算子包是否部署成功、`LD_LIBRARY_PATH` 是否包含 `op_api/lib` |
| `cmake` 找不到 ASC 包 | 确认已 `source set_env.sh`，且 CANN 版本支持 `npu_op_*` CMake 模块（8.x 最新版） |
| 结果异常（尾部数据错误） | 确认输入总元素个数为 16 的整数倍 |
| 更换 AI 处理器型号 | 同步修改顶层 CMake 的 `ASCEND_SOC_SERIES` 与 Host 侧 `AddConfig("...")` 后重新编译部署 |
