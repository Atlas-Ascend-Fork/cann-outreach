# add_custom 自定义算子（Ascend C）

对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`，即 **z = x + y**。

## 算子规格

| 项目 | 说明 |
| --- | --- |
| 算子名 | `add_custom`（框架内算子类型名为 `AddCustom`，核函数入口 `add_custom`，遵循框架"大驼峰 → 小写下划线"命名规则） |
| 输入 | `x`、`y`：2 维张量 `[N2, N1]`，`float16`，ND 格式 |
| 输出 | `z`：与 `x` 同形状、同类型（`float16`，ND） |
| 数学公式 | `z = x + y`（逐元素加法） |
| 实现语言 | Ascend C（CANN 8.x 工程化算子开发方式） |

## 工程结构

```
CANN
├── AddCustom                     # 算子工程
│   ├── build.sh                  # 一键编译打包脚本
│   ├── scripts                   # 算子包安装/卸载脚本
│   │   ├── install.sh
│   │   └── uninstall.sh
│   ├── CMakeLists.txt            # 工程顶层 CMake（声明算子包）
│   ├── op_host                   # Host 侧
│   │   ├── add_custom.cpp        # 算子原型注册 + InferShape/InferDataType + TilingFunc
│   │   └── CMakeLists.txt        # 生成 aclnn 调用代码、编译 Tiling 库
│   └── op_kernel                 # 核函数侧
│       ├── add_custom.cpp        # 核函数实现（多核切分 + 双缓冲流水）
│       ├── add_custom_tiling.h   # TilingData 结构定义（Host/Kernel 共享）
│       └── CMakeLists.txt        # 编译核函数
└── AddCustomTest                 # 端到端验证工程（aclnn 单算子 API 调用）
    ├── main.cpp
    └── CMakeLists.txt
```

## 关键设计

- **多核切分**：Host 侧 `TilingFunc` 通过 `SetSimdNumBlocks(8)` 让 8 个 AI Core 参与计算，每核处理 `totalLength / 8` 个元素（`GetBlockIdx() * blockLength` 定位本核区间）。
- **分块 + 双缓冲**：每核数据再按 `TILE_NUM=8` 分块，配合 `BUFFER_NUM=2` 双缓冲与 `SetFlag/WaitFlag` 事件机制，实现 GM→UB 搬运、Vector 计算、UB→GM 写回的流水化。
- **形状约束**：Kernel 侧要求 `totalLength / 8核 / 8分块 / 2缓冲 == 128`，即**输入总元素数需为 16384**（如 `[8, 2048]`、`[4, 4096]` 等）。如需支持其它形状，请按同一关系调整 Host 侧 `NUM_BLOCKS`/`TILE_NUM` 与 Kernel 侧 `BUFFER_NUM`/`STATIC_TILE_LENGTH`。

## 编译部署（Linux + CANN 环境）

> 本目录在 Windows 下编写；编译与运行需在已安装 CANN 的 Linux 环境（Atlas A2/A3 等 NPU 机器）进行。

### 使用构建脚本（推荐）

```bash
cd AddCustom
./build.sh ascend910b          # 替换为实际 AI 处理器系列（ascend910b / ascend310p 等）
./scripts/install.sh           # 安装算子包，并将 op_api/lib 加入当前会话 LD_LIBRARY_PATH
```

- `build.sh` 会自动 source CANN 环境变量，并在 Host 侧 `AddConfig` 与构建目标不一致时给出告警；完整参数：`./build.sh [SOC_SERIES] [BUILD_DIR] [PARALLEL]`。
- 卸载算子包：`./scripts/uninstall.sh`（删除 `$ASCEND_OPP_PATH/vendors/customize/`）。

### 手动构建

```bash
# 0. 加载 CANN 环境变量（每次新开终端执行）
source /usr/local/Ascend/cann/set_env.sh

# 1. 替换构建目标：将 3 处 ascendxxx 改为实际 AI 处理器系列
#    （AddCustom/CMakeLists.txt 中 ASCEND_SOC_SERIES 与 op_host/add_custom.cpp 中 AddConfig 需一致）
#    例如：ascend910b / ascend310p，具体取值以所装 CANN 版本支持的产品形态为准

# 2. 编译算子包
cd AddCustom
cmake -S . -B build
cmake --build build --target binary package --parallel 8

# 3. 部署算子包（产物 build/custom_opp_*.run）
./build/custom_opp_*.run
# 部署到 $ASCEND_OPP_PATH/vendors/customize/（op_api / op_impl / scripts / version.info）

# 4. 设置单算子 API 库路径
export LD_LIBRARY_PATH=/usr/local/Ascend/cann/opp/vendors/customize/op_api/lib/:${LD_LIBRARY_PATH}
```

## 验证运行

```bash
cd AddCustomTest
mkdir -p build && cd build
cmake ../ -DCMAKE_SKIP_RPATH=TRUE
make
cd ..
./output/execute_add_op
```

输出 `test pass` 表示端到端流程跑通：2 维 `[8, 2048]`、float16、ND 格式的 `x + y` 逐元素加法结果全部正确。

## 失败排查

- `not found` 类动态库错误 → 检查 CANN 环境变量是否加载、算子包是否部署成功、`LD_LIBRARY_PATH` 是否包含 `vendors/customize/op_api/lib`。
- 运行时断言 `runtime tileLength must match template tileLength` → 输入总元素数与 `NUM_BLOCKS`/`TILE_NUM`/`BUFFER_NUM`/`STATIC_TILE_LENGTH` 配套关系不满足（需为 16384）。
- 编译失败 → 检查 `ASCEND_SOC_SERIES` 取值是否为当前 CANN 版本支持的产品系列，且 Host 侧 `AddConfig` 与之一致。
