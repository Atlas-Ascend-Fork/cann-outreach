# add_custom 算子（Ascend C）

对两个 2 维 float16 张量 x、y（ND 格式，shape `[N1, N2]`）执行逐元素加法，输出 z = x + y。

## 目录结构

```
AddCustom/
├── build.sh                   # 编译入口脚本
├── CMakeLists.txt             # 工程顶层 CMake 配置
├── op_host/
│   └── add_custom.cpp         # Host 侧：算子注册 + Tiling 实现
├── op_kernel/
│   ├── add_custom.cpp         # Kernel 侧：核函数实现
│   └── add_custom_tiling.h    # TilingData 结构定义
├── scripts/
│   ├── add_custom.json        # 算子原型定义（msopgen 输入）
│   ├── gen_data.py            # 测试数据生成
│   └── verify_result.py       # 结果校验
└── README.md
```

## 开发方式

方式一（推荐）：用 CANN 工具 msopgen 生成标准工程骨架，再用本目录的实现文件替换：

```bash
# 1. 加载 CANN 环境变量（路径按实际安装位置调整）
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 2. 由 add_custom.json 生成算子工程骨架（ascendxxyy 换成实际芯片型号，如 ascend910b）
msopgen gen -i scripts/add_custom.json -c ai_core-ascendxxyy -lan cpp -out AddCustom

# 3. 用本目录文件覆盖骨架中的三个实现文件
#    - op_kernel/add_custom.cpp       <- 本目录 op_kernel/add_custom.cpp
#    - op_kernel/add_custom_tiling.h  <- 本目录 op_kernel/add_custom_tiling.h
#    - op_host/add_custom.cpp         <- 本目录 op_host/add_custom.cpp
#    （若生成的骨架里已含算子注册框架代码，保留框架代码、仅替换 TilingFunc 及 IMPL_OP 部分）
```

方式二：直接在本目录执行编译（工程已含 build.sh / CMakeLists.txt）。

## 编译

```bash
cd AddCustom
./build.sh
# 或手动执行：
# cmake -S . -B build_out
# cmake --build build_out --target binary package --parallel 8
```

## 安装与验证

```bash
# 安装自定义算子包
./custom_opp_*.run

# 加载环境后即可通过单算子 API（aclnnAddCustom）调用
```

## 关键实现说明

- **多核切分**：Tiling 时按 `coreNum`（≤8）切分数据，每核再切成 `tileNum * BUFFER_NUM` 块做三级流水（CopyIn → Compute → CopyOut），双缓冲（BUFFER_NUM=2）隐藏搬运延迟。
- **数据类型/格式**：全链路 `float16` + `FORMAT_ND`；Kernel 中对应 `half` 类型。
- **对齐约束**：为保证 `DataCopy` 32B 对齐，建议元素总数 `N1*N2` 满足 `N1*N2 % (coreNum * tileNum * BUFFER_NUM) == 0`（如 8*2048 = 16384）。任意非对齐长度需参考尾块处理（DataCopyParams 或 mask 计算）扩展 `TilingFunc` 与 `Process`。
- **核函数入口**：`add_custom(x, y, z, workspace, tiling)`，通过 `GET_TILING_DATA` 反序列化 Host 下发的参数。

## 依赖

- CANN Toolkit ≥ 8.0（含 Ascend C 编译器 ccec）
- CMake ≥ 3.19、G++ ≥ 7.5、Python ≥ 3.9（msopgen 依赖）
- 昇腾 AI 处理器（如 Atlas A2 / Ascend 910B 系列）
