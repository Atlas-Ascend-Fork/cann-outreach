# add_custom 算子（Ascend C 自定义算子）

## 1. 算子定义

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom`（算子类型 `AddCustom`，Kernel 入口 `add_custom`） |
| 功能 | 对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z` |
| 数学公式 | `z = x + y` |
| Shape | 2 维 `[N2, N1]`，`x`、`y`、`z` 形状相同 |
| 数据类型 | `float16` |
| 数据格式 | `ND` |

## 2. 目录结构

```
add_custom/
├── CMakeLists.txt            # 顶层 CMake（定义 RUN 算子包）
├── CMakePresets.json         # 编译配置项（SOC 系列、vendor 等）
├── build.sh                  # 编译入口脚本
├── add_custom.json           # msOpGen 算子原型定义（float16/ND）
├── op_host/                  # Host 侧实现
│   ├── CMakeLists.txt        # 生成 aclnn/原型/Tiling 库
│   └── add_custom.cpp        # 算子原型注册、Shape/类型推导、Tiling 实现
├── op_kernel/                # Kernel 侧实现
│   ├── CMakeLists.txt        # 核函数编译配置
│   ├── add_custom.cpp        # Ascend C 算子实现（核心）
│   └── add_custom_tiling.h   # Tiling 数据结构（Host/Kernel 共用）
└── test/
    └── main.cpp              # NPU 端到端验证（aclnn 二段式调用）
```

## 3. 核心实现要点

- **Kernel 侧（`op_kernel/add_custom.cpp`）**
  - 数据通路：`GM →(DataCopy) UB(VECIN) →(AscendC::Add) UB(VECOUT) →(DataCopy) GM`；
  - 多核调度：总数据按 `GetBlockNum()` 向上取整均分，每核处理
    `[coreIdx * perCore, min(coreIdx * perCore + perCore, totalLength))`，
    末尾核处理余数——任意元素数（含不能被核数整除、元素数小于核数）均无遗漏、无越界；
  - 单轮搬运 `BLOCK_LEN = 16384` 个 float16 元素（32KB/缓冲，3 缓冲共 96KB，小于 910B UB 容量）。
- **Host 侧（`op_host/add_custom.cpp`）**
  - `TilingFunc`：取输入 0 的总元素数 `N2 * N1` 写入 `AddCustomTilingData.totalLength`，
    设置 AI Core 数（910b 为 24），声明 workspace 为 0；
  - `InferShape`：输出形状 = 输入 `x` 形状；`InferDataType`：输出类型 = 输入 `x` 类型；
  - `ops::AddCustom`：原型注册，`x`/`y`/`z` 均为 `float16 + ND`，绑定 Tiling 函数与 `ascend910b` 配置。

## 4. 编译与安装（Linux + CANN 8.x，昇腾 910B）

```bash
# 1. 设置 CANN 环境
source /usr/local/Ascend/ascend-toolkit/set_env.bash

# 2. 编译（产物 build_out/custom_opp_*.run）
cd add_custom
bash build.sh

# 3. 安装算子包
./build_out/custom_opp_*.run --install-path=$HOME --quiet

# 4. 设置算子包环境
source $HOME/vendors/customize/bin/set_env.bash
```

## 5. 验证测试

```bash
cd add_custom/test
g++ -I$ASCEND_TOOLKIT_HOME/include \
    -I$HOME/vendors/customize/op_api/include \
    -L$ASCEND_TOOLKIT_HOME/lib64 \
    -L$HOME/vendors/customize/op_api/lib \
    main.cpp -lcust_opapi -lnnopbase -lacl_rt -o test_add_custom
source $HOME/vendors/customize/bin/set_env.bash
./test_add_custom        # 期望输出: result is: 3.0 ... 及 test pass
```

测试用例：`x`、`y` 为 `[8, 2048]` float16 ND 张量，`x = 1.0`、`y = 2.0`，校验 `z` 全为 `3.0`。

## 6. 其他芯片适配说明

- 修改 `CMakePresets.json` 中 `ASCEND_SOC_SERIES`（如 `ascend310p3`）；
- 修改 `op_host/add_custom.cpp` 中 `BLOCK_DIM`（310 系列为 8）与 `AddConfig` 卡型；
- `op_kernel` 代码无需改动（`half` 类型与 API 在各卡型通用）。
