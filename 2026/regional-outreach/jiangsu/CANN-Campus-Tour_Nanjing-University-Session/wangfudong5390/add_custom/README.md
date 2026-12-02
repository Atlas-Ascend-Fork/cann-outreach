# AddCustom 算子（add_custom）

基于 **Ascend C** 框架实现的双张量逐元素加法算子，面向 Ascend AI 处理器（示例目标：`ascend910b`，Atlas A2 系列）。

---

## 一、功能实现说明

| 项目 | 内容 |
| --- | --- |
| 算子名称 | `add_custom` |
| 功能描述 | 对两个输入张量 `x, y` 执行逐元素加法，返回结果张量 `z` |
| 数学公式 | `z = x + y`（`x, y, z` 均为张量） |
| 数据形状 | 2 维，如 `[N2, N1]` |
| 数据类型 | `float16` |
| 数据格式 | `ND` |
| 实现框架 | Ascend C（Host + Kernel 两侧） |
| 目标芯片 | `ascend910b`（可按需替换为其他型号） |

### 输入 / 输出定义

| 名称 | 方向 | 类型 | 格式 | 说明 |
| --- | --- | --- | --- | --- |
| `x` | 输入 | `float16` | `ND` | 2 维张量 `[N2, N1]` |
| `y` | 输入 | `float16` | `ND` | 2 维张量 `[N2, N1]`，与 `x` 形状一致 |
| `z` | 输出 | `float16` | `ND` | 结果张量，形状与 `x` 相同 |

### 计算流程

1. **Host 侧 Tiling**（`op_host/add_custom_tiling.cpp`）：
   - 按输入 `x` 的元素总数计算 `totalLength`；
   - 配置 `NUM_BLOCKS = 8` 个 AIV Block 参与切分；
   - 每个 Block 内部分 `TILE_NUM = 8` 块，随 TilingData 下发给 Kernel。
2. **Kernel 侧执行**（`op_kernel/add_custom.cpp`）：
   - 每个 AIV Block 负责连续的 `blockLength = totalLength / BlockNum` 个元素；
   - 使用 **双缓冲流水线**：`GM → UB（MTE2）→ SIMD Add → UB → GM（MTE3）`；
   - SIMD 直接执行 float16 逐元素加法，结果写回 GM。

---

## 二、目录结构

```
AddCustom/
├── CMakeLists.txt              # 顶层 CMake：设置 CANN 路径与 SOC 型号
├── build.sh                    # 一键编译脚本
├── README.md                   # 本文件
├── op_host/
│   ├── CMakeLists.txt          # Host 侧 CMake
│   ├── add_custom.json         # 算子 JSON 描述（类型 / 格式 / 芯片支持）
│   ├── add_custom.cpp          # Host 侧：原型注册、Shape/DataType 推断
│   └── add_custom_tiling.cpp   # Host 侧：Tiling 实现
├── op_kernel/
│   ├── CMakeLists.txt          # Kernel 侧 CMake
│   ├── add_custom.cpp          # Kernel 侧：双缓冲流水线加法实现
│   └── add_custom_tiling.h     # Tiling 数据结构（Host / Kernel 共用）
└── scripts/
    ├── setup_env.sh            # 初始化 CANN 环境变量
    ├── build_op.sh             # 构建脚本（供 build.sh 或单独调用）
    └── run_test.sh             # 运行算子测试（依赖 CANN 测试工具）
```

---

## 三、前置条件

1. 已安装 **CANN 工具链**，默认路径 `/usr/local/Ascend/cann`（可通过 `ASCEND_HOME_PATH` 覆盖）；
2. 已安装 `cmake >= 3.10`、`make`、`g++`；
3. 目标芯片与 `ascend910b` 一致；若使用其他型号，请同步修改：
   - `CMakeLists.txt` 中的 `ASCEND_SOC_SERIES`；
   - `op_host/add_custom.cpp` 中的 `AddConfig("ascend910b")`；
   - `op_host/add_custom.json` 中的芯片名称。

---

## 四、编译命令

### 方式 1：一键脚本（推荐）

```bash
cd AddCustom
./build.sh
```

等价于：

```bash
source scripts/setup_env.sh
mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Release \
      -DASCEND_HOME_PATH="${ASCEND_HOME_PATH}" \
      -DASCEND_SOC_SERIES="${ASCEND_SOC_SERIES}" \
      ..
make -j$(nproc)
```

### 方式 2：手动 CMake

```bash
cd AddCustom
mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Release \
      -DASCEND_HOME_PATH=/usr/local/Ascend/cann \
      -DASCEND_SOC_SERIES=ascend910b \
      ..
make -j$(nproc)
```

### 构建产物

| 产物 | 路径 |
| --- | --- |
| 算子包（ops） | `build/cust/ops/` |
| Tiling 库 | `build/cust/tiling/` |
| Kernel 库 | `build/cust/ops/ascend910b/cust_kernel/` |

---

## 五、测试与验证

1. **编译验证**：执行上述构建命令，确认 Host 侧 `.so`、Tiling 库、Kernel 库均无报错；
2. **单元测试**：使用 CANN 提供的算子测试框架（如 `scripts/run_test.sh` 中约定的测试工具），构造 2 维 `float16` ND 张量用例：
   - 随机生成 `x, y`（shape 如 `[8, 1024]`）；
   - 调用 `add_custom` 得到 `z`；
   - 与 CPU 侧 `x + y`（float16）对比，确认逐元素一致；
3. **数值精度**：float16 加法为精确运算（在 fp16 可表示范围内），预期与 CPU 结果完全一致；若超出 fp16 范围，会出现饱和/溢出，属正常行为。

---

## 六、扩展说明

- **数据类型扩展**：当前 `add_custom.json` 与 Host 侧仅注册 `float16`；如需支持 `float32`，需同步修改 JSON、Host 侧 `DataType` 与 Kernel 侧 `DTYPE` 宏；
- **Shape 扩展**：当前实现按 1 维元素总数切分，天然支持任意维度的 ND 张量；若限制为 2 维 `[N2, N1]`，可在 `InferShape` 中增加维度断言；
- **芯片适配**：更换 SOC 后需确认 `NUM_BLOCKS` 与 `TILE_NUM` 与硬件 AIV Block 数量匹配（`ascend910b` 为 8 个）。
