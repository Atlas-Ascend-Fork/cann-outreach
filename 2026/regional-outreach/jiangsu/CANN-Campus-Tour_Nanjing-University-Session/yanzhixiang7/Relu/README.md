# Relu 算子（AscendC）

基于 **AscendC** 框架开发的自定义算子工程，结构对齐 CANN 8.x 官方自定义算子样例（ops-cv `add_example` 模板）。

## 1. 功能说明

- **算子名称**：`Relu`
- **计算公式**：`y = max(x, 0)`
- **输入输出**：1 个输入 `x`、1 个输出 `y`
- **Shape**：4 维（如 `[N4, N3, N2, N1]`），输出与输入同形
- **数据类型**：`float16`
- **数据格式**：`ND`

| 参数名 | 输入/输出 | 数据类型 | 数据格式 |
|--------|-----------|----------|----------|
| x      | 输入      | float16  | ND（4维）|
| y      | 输出      | float16  | ND（4维）|

## 2. 工程结构

```
Relu/
├── CMakeLists.txt                     # 工程根CMake（子目录遍历）
├── relu_op.json                       # 算子原型json（供msopgen生成独立工程使用）
├── README.md
├── op_kernel/                         # kernel侧（AI Core上执行）
│   ├── relu.cpp                       # kernel入口（按tiling模板schMode实例化）
│   ├── relu.h                         # kernel类：Init/Process/CopyIn/Compute/CopyOut
│   ├── relu_tiling_data.h             # ReluTilingData结构（host/kernel共用）
│   └── relu_tiling_key.h              # tiling key模板参数声明（fp16单模式）
├── op_host/                           # host侧（CPU上执行）
│   ├── CMakeLists.txt                 # add_modules_sources(OPTYPE relu ACLNNTYPE aclnn)
│   ├── relu_def.cpp                   # 算子注册（OpDef：输入输出规格/SOC配置）
│   ├── relu_infershape.cpp            # InferShape / InferDataType
│   ├── relu_tiling.cpp                # host tiling（核切分+UB切分+tiling key）
│   └── config/ascend910b/
│       ├── relu_binary.json           # 二进制kernel匹配配置
│       └── relu_simplified_key.ini    # simplified_key_mode配置
├── op_graph/                          # GEIR（图模式注册）
│   ├── CMakeLists.txt
│   ├── relu_proto.h                   # REG_OP(Relu)
│   ├── relu_graph_infer.cpp           # 图引擎侧InferDataType
│   └── fusion_pass/                   # 融合pass占位
├── examples/
│   ├── test_aclnn_relu.cpp            # aclnn（eager）调用样例，含逐元素校验
│   └── test_geir_relu.cpp             # GE图模式调用样例
└── tests/ut/
    ├── op_host/
    │   ├── test_relu_tiling.cpp       # tiling UT（期望值推导见文件头注释）
    │   └── test_relu_infershape.cpp   # shape/数据类型推理 UT
    └── op_kernel/
        ├── test_relu.cpp              # kernel ICPU仿真 UT
        ├── relu_tiling.h              # UT用tiling辅助宏
        └── relu_data/
            ├── gen_data.py            # 输入+黄金数据生成
            └── compare_data.py        # 结果精确比对
```

## 3. 环境要求

- **昇腾 Linux 环境**（Atlas A2/A3 系列等，驱动 + CANN 8.x toolkit 已安装）；
- 默认目标芯片 `ascend910b`（见 `op_host/relu_def.cpp` 与 `op_host/config/ascend910b/`）；
- Python 3 + numpy（UT 数据生成/比对）；
- 注意：本工程**不能在 Windows 上直接编译**，下文编译运行命令均在昇腾 Linux 环境执行。

## 4. 构建与运行

本工程代码与 CANN 官方算子库样例（如 ops-cv 的 `add_example`）结构一致，提供两种构建路径。

### 方式A：集成到 CANN 算子库工程（推荐）

以 ops-cv 类算子库为例：

1. 将 `Relu/` 目录复制到算子库工程的 `examples/` 下（与 `add_example` 同级）；
2. 修改算子库**顶层** `CMakeLists.txt`，在 `add_subdirectory(examples)` 的条件中追加本算子，例如：
   ```cmake
   if("add_example" IN_LIST ASCEND_OP_NAME OR "relu" IN_LIST ASCEND_OP_NAME)
     add_subdirectory(examples)
   endif()
   ```
3. 执行样例（在算子库工程根目录）：
   ```bash
   # aclnn（eager）调用：编译并运行 examples/test_aclnn_relu.cpp
   bash build.sh --run_example relu eager cust --vendor_name=custom

   # GE图模式调用：编译并运行 examples/test_geir_relu.cpp
   bash build.sh --run_example relu graph
   ```
4. 预期结果：
   - aclnn 样例：打印 `Relu aclnn sample: all 128 elements PASSED!`（128 = 4×2×4×4，逐元素校验 `y == max(x, 0)`）；
   - GE 图模式样例：打印 `Session run ir compute graph success`，并在当前目录 dump 输入/输出 `.bin` 文件。

### 方式B：msopgen 独立自定义算子工程

1. 使用本工程提供的算子原型 `relu_op.json` 生成独立工程骨架：
   ```bash
   ${ASCEND_HOME_PATH}/python/site-packages/bin/msopgen gen \
       -i ./relu_op.json -c ai_core-ascend910b -lan cpp -out ./ReluStandalone
   ```
2. 用本工程代码**覆盖**生成工程中对应的开发文件（保留生成工程的 `build.sh`、`cmake/`、`framework/`、`scripts/` 等构建骨架）：
   - `op_kernel/` 下 4 个文件、`op_host/` 下 3 个 cpp + `config/` 目录（按生成工程实际目录名对齐）；
3. 编译并打自定义算子包、安装后，再编译运行 `examples/` 下的样例（编译方式参考 CANN 文档“算子调用”章节的自定义算子 CMake 示例，链接 `libcust_opapi.so`）。

## 5. 单元测试（UT）

| UT | 内容 | 关键点 |
|----|------|--------|
| `tests/ut/op_host/test_relu_tiling.cpp` | host tiling 参数计算 | 平台参数 910b/64核/UB 262144B（实际可用少256B）；期望 `totalNum=2048, blockFactor=32, ubFactor=26176`，`tilingKey=0`，workspace `{0}`；另含输出shape不一致、3维输入两个负向用例 |
| `tests/ut/op_host/test_relu_infershape.cpp` | shape/数据类型推理 | 输出shape=输入shape；非4维报错；非float16报错 |
| `tests/ut/op_kernel/test_relu.cpp` | kernel ICPU 仿真 | shape [32,4,4,4]、64核、fp16，与黄金数据逐元素精确比对（`PASSED!`） |

在算子库工程中开启 UT 构建（以算子库自身 build 脚本/选项为准，通常为）：

```bash
cmake ... -DENABLE_TEST=ON -DUT_TEST_ALL=ON    # 或分别开启 -DOP_HOST_UT=ON / -DOP_KERNEL_UT=ON
```

> 说明：kernel UT 的数据路径 `dataPath`（`test_relu.cpp` 中）按“工程位于算子库 `examples/Relu/` 下”的布局书写；若放在其他位置，请同步调整该相对路径。

## 6. 实现要点

- **核切分**（`relu_tiling.cpp`）：`blockFactor = ceil(totalNum / coreNum)`，实际用核 `usedCoreNum = ceil(totalNum / blockFactor)`，数据量小于核数时不启动空核。
- **UB 切分**：输入队列双缓冲(2) + 输出队列双缓冲(2) + 全0向量(1) 共 5 块，`ubFactor = floorAlign(floor(ubSize / 2B / 5), 向量单元)`。
- **Relu 计算**（`relu.h`）：预填充一个 UB 全0向量 `zeroLocal`，计算阶段用 `AscendC::Max(y, x, zeroLocal, len)` 实现 `y = max(x, 0)`。
- **边界处理**：最后一块数据可能不足 `ubFactor` 且不保证对齐向量单元，统一用 `DataCopyPad` 按实际字节数搬运、按实际元素数计算。
  - 说明：官方样例 `add_example` 的核内偏移公式在“总数据量不能被 `blockFactor` 整除”时存在越界风险（长度公式用 `idx-1`、偏移公式用 `idx`，不一致），本工程改为统一的 0 起始索引公式（`offset = blockFactor * idx`），任意 shape 下均不越界。
- **tiling key**：fp16 单模式（`RELU_TPL_SCH_MODE_0 = 0`）；未来扩展数据类型时在 `relu_tiling_key.h` 增加 mode 并在 `relu.cpp` 增加模板分支即可。

## 7. binary.json 说明

`op_host/config/ascend910b/relu_binary.json` 中的 `bin_filename` 必须与 opc 编译生成的 kernel 二进制名一致。本工程提供的是**零值占位名**：

- 部分 CANN 版本构建时若该配置缺失会自动生成，无需处理；
- 若构建/运行报“找不到匹配的 kernel 二进制”，以构建日志或产物目录中实际的 `Relu_*.o` 文件名替换占位值即可；
- `shape` 中的 4 个 `-2` 表示 4 维动态 shape。

## 8. 约束说明

- 仅支持 **4 维**、**float16**、**ND** 格式（InferShape/InferDataType/Tiling 均做校验，违反时返回 `GRAPH_FAILED`）；
- 总元素数为 0 的 shape（含 0 维）不支持，tiling 阶段报错；
- 默认仅配置 `ascend910b`。支持其他芯片时：在 `relu_def.cpp` 追加 `AddConfig("<soc>", aicoreConfig)`，并补充 `op_host/config/<soc>/` 目录配置；
- 本算子不使用 workspace（大小为 0）。

## 9. 参考

- CANN 官方《Ascend C 自定义算子开发指南》（CANN 8.x）
- CANN 官方算子库 ops-cv 的 `examples/add_example` 样例（本工程结构与 API 用法与其对齐）
