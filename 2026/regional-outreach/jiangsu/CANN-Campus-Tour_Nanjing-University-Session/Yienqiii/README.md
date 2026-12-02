# Gcd123 算子（Ascend C 框架）

求最大公约数（GCD）自定义算子：`out = gcd(self, other)`。

## 1. 算子规格

| 项目 | 内容 |
| --- | --- |
| 算子名称 | gcd123（OpType: `Gcd123`，kernel 函数名: `gcd123`） |
| 功能 | 求最大公约数 |
| 输入 | 2 个：`self`、`other` |
| 输出 | 1 个：`out` |
| Shape | 4 维，如 `[N4, N3, N2, N1]` |
| Broadcast | `self` 与 `other` 各维度满足 Broadcast 关系（相等或其中一方为 1）；`out` 的 shape 为两者 Broadcast 结果 |
| 数据类型 | float16（输入输出一致） |
| 数据格式 | ND |
| 开发框架 | Ascend C（CANN 8.x 标准自定义算子工程） |

## 2. 计算语义（float16 输入）

1. 每个输入元素先按**向零截断**转为整数，再取绝对值（如 3.5 → 3，-8.9 → 8）；
2. **NaN 与 ±Inf 先按 0 处理，再参与 GCD 计算**（即 `gcd(NaN, 5) = gcd(0, 5) = 5`）；
3. 使用**欧几里得算法**求最大公约数，`gcd(0, 0) = 0`，`gcd(0, b) = |b|`；
4. 结果不超过 65504（float16 最大有限值），可无损转回 float16 输出。

## 3. 目录结构

```
gcd123
├── CMakeLists.txt            # 工程顶层构建脚本
├── CMakePresets.json         # CMake 预设
├── build.sh                  # 编译入口: sh build.sh [soc_version]
├── gcd123.json               # msOpGen 算子原型定义文件
├── op_host
│   ├── CMakeLists.txt        # 原型库/Tiling 库构建
│   ├── gcd123_tiling.h       # TilingData 结构定义
│   └── gcd123.cpp            # 原型注册、Broadcast shape 推导、Tiling 实现
├── op_kernel
│   ├── CMakeLists.txt        # 核函数库构建
│   └── gcd123.cpp            # 核函数实现（行级 Broadcast + GCD）
├── scripts
│   ├── package.sh            # 一键编译 + 安装算子包: sh scripts/package.sh [soc_version]
│   ├── run_st.sh             # 运行 msopst 系统测试: sh scripts/run_st.sh [soc_version]
│   └── uninstall.sh          # 卸载已安装的自定义算子包: sh scripts/uninstall.sh
└── example
    ├── gcd123_case.json      # msopst 系统测试用例（同 shape/外层广播/最内维广播）
    └── test_golden.py        # numpy golden 参考与自检脚本
```

## 4. 环境要求

- Linux + 昇腾 AI 处理器（如 Atlas 800I/900，Ascend 910B 等）
- CANN 8.x（`source $ASCEND_HOME_PATH/set_env.sh` 配置环境变量）
- `npu-smi info` 确认设备；把 `op_host/gcd123.cpp` 中 `AddConfig("ascend910b")` 与
  CMake 的 `ASCEND_SOC_SERIES` 替换为实际型号

## 5. 编译与部署

### 方式 A（推荐）：msOpGen 生成工程骨架

```bash
# 1. 用本目录 gcd123.json 作为原型定义生成工程
${ASCEND_HOME_PATH}/python/site-packages/bin/msopgen gen -i ./gcd123.json \
    -c ai_core-<soc_version> -lan cpp -out ./gcd123_msopgen

# 2. 用本目录 op_host/ 与 op_kernel/ 下的三个实现文件替换生成工程中的同名文件:
#    op_host/gcd123_tiling.h, op_host/gcd123.cpp, op_kernel/gcd123.cpp
#    (CMakeLists 以 msOpGen 生成的为准)

# 3. 编译
cd ./gcd123_msopgen
sh build.sh <soc_version>

# 4. 安装算子包
bash build_out/gcd123*.run --prefix=$ASCEND_HOME_PATH/custom/ops
```

### 方式 B：直接使用本目录手写 CMake（CANN 9.x DDK 风格）

```bash
sh build.sh <soc_version>
bash build_out/gcd123*.run --prefix=$ASCEND_HOME_PATH/custom/ops
```

## 6. 测试

### 系统测试（msopst）

```bash
cd $ASCEND_HOME_PATH/tools/ascend_system_test
python3 ascend_system_test.py \
    -b example/gcd123_case.json \
    -n "Test_Gcd123" \
    -d <soc_version>
```

### golden 对比（数值正确性）

```bash
cd example
python3 test_golden.py selfcheck                 # 语义自检（任意机器可跑）
python3 test_golden.py gen 2,1,4,32 2,3,4,32 data   # 生成输入与 golden
# 用单算子调用/ATC 模型方式运行算子得到 out.bin 后:
python3 test_golden.py verify out.bin data/golden.bin
```

## 7. 核函数实现说明

- **行级 Broadcast 映射**：输出按最内维 N1 拆成行，行号 `(r0,r1,r2)` 通过 Host 侧
  预计算的**广播步长**（size 为 1 的维度步长为 0）映射到 `self`/`other` 的 GM 偏移，
  覆盖任意 4 维 Broadcast 组合；
- **最内维广播**：输入最内维为 1 时只读 1 个元素并用 `Fill` 填充整块，避免越界读 GM；
- **数据搬运**：GM↔UB 使用 `DataCopy` 矢量搬运（块大小 32 元素），队列双缓冲；
- **GCD 计算**：GCD 是数据依赖的循环运算，VEC 矢量单元上没有对应的硬件指令，
  这里采用**标量欧几里得循环**逐元素计算（`ToGcdInt` + `GcdScalar`），正确性优先。
  若需提升性能，可将欧几里得循环改写为矢量迭代：`Max` 防除零 + `Div/Mul/Sub` 组合
  取模 + 固定迭代次数（fp16 值域下 32 次足够），再配合 `Reduce` 提前终止；
- **多核切分**：Host 侧按行数均分到最多 8 个 AI Core（行少则核少）。

## 8. 限制与 FAQ

- 仅支持**静态 shape**（动态维度会在 Tiling 阶段报错）；
- 输入只支持 **float16**（原型注册限制）；
- `N1`（最内维）较小时按行切分粒度变粗，性能会下降；
- 若所用 CANN 版本的 `OpDef` 不支持 `SetInferDataType`，删除该行即可
  （原型只注册了 float16，输出类型推导唯一）；
- 若 CANN 版本对 `Select`/`Cast` 等接口支持不同，优先按 CANN 8.x 经典
  Ascend C API 命名（本实现仅使用 DataCopy/Fill/GetValue/SetValue 等基础接口，
  兼容性最好）。
