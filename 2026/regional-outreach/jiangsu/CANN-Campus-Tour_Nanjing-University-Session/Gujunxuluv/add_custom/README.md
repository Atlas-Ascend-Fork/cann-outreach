# add_custom 算子（AscendC）

## 1. 算子规格

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom`（OpType 注册名 `AddCustom`，见命名说明） |
| 功能 | 逐元素加法：`z = x + y` |
| 输入 | `x`、`y`：float16 / ND |
| 输出 | `z`：float16 / ND |
| Shape | 2 维 `[N2, N1]`，`x` 与 `y` 的 shape 必须一致 |
| 数据格式 | ND |
| 开发框架 | AscendC（CANN 8.x 自定义算子工程化开发流程） |
| workspace | 不需要（0） |

命名说明：CANN 要求 OpType（原型注册名）采用大驼峰，故原型类为
`AddCustom`、aclnn 接口为 `aclnnAddCustomGetWorkspaceSize` / `aclnnAddCustom`；
kernel 入口函数与工程文件采用小写下划线形式 `add_custom`，与需求中的算子名称一致。

## 2. 目录结构

```
add_custom/
├── README.md
├── build.sh                  # 编译入口脚本（CANN 8.5+ 编译拓展模式；./build.sh [clean]）
├── CMakeLists.txt            # 工程顶层 CMakeLists（npu_op_package 定义 run 包）
├── CMakePresets.json         # 编译配置项（芯片型号 / vendor / CANN 路径）
├── scripts/
│   ├── deploy.sh             # 部署编译产物 run 包到 CANN 环境
│   └── clean.sh              # 清理编译产物
├── op_host/
│   ├── add_custom.cpp        # Host 侧：算子原型注册 + InferShape + TilingFunc
│   └── CMakeLists.txt        # Host 侧 CMakeLists（代码生成 + Tiling/ACLNN/GRAPH 库）
├── op_kernel/
│   ├── add_custom.cpp        # AscendC Kernel：双缓冲流水线逐元素加法
│   ├── add_custom_tiling.h   # TilingData 结构体（标准 C++ 定义，Host/Kernel 共用）
│   └── CMakeLists.txt        # Kernel 侧 CMakeLists（npu_op_kernel_library 编译 kernel 库）
└── test/
    ├── add_custom_test.cpp   # aclnn 单算子调用测试示例（NPU 环境运行）
    ├── CMakeLists.txt        # 测试工程 CMakeLists（链接算子包 op_api 库）
    └── test_logic_sim.py     # Tiling/切分/流水线逻辑的 Python 等价性自测（本机可跑）
```

## 3. 实现方案

### 3.1 Host 侧（op_host/add_custom.cpp）

- **原型注册**（`namespace ops`）：`AddCustom : public OpDef`，声明 2 输入 1 输出
  （float16 / ND），关联 `InferShape` 与 `TilingFunc`，通过 `OP_ADD(AddCustom)` 注册；
  声明支持 ascend910 / ascend910b / ascend310p / ascend310b。
- **InferShape**（`namespace ge`）：校验 `x`、`y` 均为 2 维且 shape 一致，
  输出 `z` 的 shape 与 `x` 相同。
- **TilingFunc**（`namespace optiling`）：
  - `BLOCK_DIM = 8`：启动 8 个 AI Core（310/910 系列均 ≥ 8 个 AIV 核）；
  - `TILE_MAX = 1024`：按“最坏核”的数据量动态计算 `tileNum`，保证单 tile 不超过
    1024 个元素（float16 下 2KB），从而把 Kernel 侧 UB 占用限制在
    3 队列 × 2 缓冲 × 2KB < 24KB，兼容 310p 的 UB 容量；
  - `TilingData = { totalLength, tileNum }` 传给 Kernel。

### 3.2 Kernel 侧（op_kernel/add_custom.cpp）

计算流程分三级切分 + 双缓冲流水：

1. **多核切分**：`totalLength` 平均分给 `GetBlockNum()` 个核，余数逐个分给前
   `rem` 个核，每核处理连续区间 `[coreStart, coreStart + coreLen)`。
2. **tile 切分**：每核数据再切 `tileNum` 个 tile，前 `tileRem` 个 tile 各多 1 元素。
3. **双缓冲流水线**（`BUFFER_NUM = 2`）：`CopyIn`（GM→UB）/ `Compute`（`Add` 向量加法）/
   `CopyOut`（UB→GM）三段重叠，调度如下（`tileNum = N`）：

   | 步 i | CopyIn | Compute | CopyOut |
   | --- | --- | --- | --- |
   | 0 | tile0→buf0 | — | — |
   | 1 | tile1→buf1 | tile0(buf0) | — |
   | 2 | tile2→buf0 | tile1(buf1) | tile0(buf0) |
   | … | … | … | … |
   | N+1 | — | tile(N-1) | tile(N-1) |

   循环共 `N + BUFFER_NUM` 步，保证每个 tile 恰好搬入、计算、回写各一次；
   相邻两步复用同一 UB 槽位时，被覆写的数据已不再被读取（CopyOut 读取的 z 缓冲
   与 CopyIn 覆写的 x/y 缓冲相互独立）。

## 4. 前置条件

- Linux + Ascend 设备（ascend910 / ascend910b / ascend310p / ascend310b）
- CANN 8.5.0 及以上（商用版或社区版；构建采用 CANN 8.5+ 的“算子工程编译拓展”
  模式，`npu_op_*` cmake 接口由 CANN 软件包内置提供），且已执行
  `source $ASCEND_HOME_PATH/set_env.sh`
- CMake ≥ 3.16（使用 `CMakePresets.json` 需 ≥ 3.19，`build.sh` 会自动兼容）

## 5. 编译与部署

1. 按实际环境修改 `CMakePresets.json`（`build.sh` 传参会覆盖同名项，二选一即可）：
   - `ASCEND_CANN_PACKAGE_PATH`：CANN 软件包安装路径；
   - `ASCEND_COMPUTE_UNIT`：目标芯片型号（`npu-smi info` 查询 Name 字段，
     如 `ascend910b`）。
2. 编译（自动生成 aclnn 接口、Tiling 动态库、Kernel 二进制，并打包为 run 包）：

   ```bash
   ./build.sh              # 产物在 build_out/，包含 custom_opp_*.run
   ./build.sh clean        # 清理编译产物
   ```
3. 部署 run 包（默认安装到 `$ASCEND_OPP_PATH`，可用参数指定其他路径）：

   ```bash
   bash scripts/deploy.sh [install_path]
   # 部署后调用 aclnn 单算子接口需设置：
   export LD_LIBRARY_PATH=<install_path>/vendors/customize/op_api/lib:$LD_LIBRARY_PATH
   ```
   部署后算子包目录包含 `op_api`（`aclnn_add_custom.h`、`libcust_opapi.so`）、
   `op_impl`（Kernel 二进制 + Tiling 动态库）、`op_proto`（原型动态库）等。

说明：
- CANN 8.5.0 以下版本不提供 `npu_op_*` 编译拓展接口：请先用 `msOpGen` 生成
  `add_custom` 工程骨架，再用本仓库 `op_host/`、`op_kernel/` 下的源文件替换
  骨架中的同名文件（保留骨架自带的构建文件）；
- 若已有现成的自定义算子工程，可将 `op_host/`、`op_kernel/` 下三个源文件
  并入该工程，并在其 `op_kernel` 构建文件中追加算子编译条目
  （`npu_op_kernel_sources` 拓展模式，或 `add_kernel_compile(AddCustom ...)`
  的 msOpGen 模式）。

## 6. 测试

### 6.1 逻辑自测（本机，无需 NPU）

`test/test_logic_sim.py` 用 Python 逐行镜像了 TilingFunc 的 tileNum 计算、
Kernel 的多核/tile 切分与双缓冲流水调度，并对随机数据做端到端数据流仿真
（校验每个 tile 的搬入/计算/回写恰好各一次、无缓冲冲突、输出逐元素等于 x+y）。

```bash
python3 test/test_logic_sim.py
```

### 6.2 NPU 端测试

1. 算子包部署后，编译 `test/` 下的示例工程（编译规则见 `test/CMakeLists.txt`）：

   ```bash
   cd test && mkdir -p build && cd build
   cmake ../ -DCANN_INSTALL_PREFIX=/usr/local/Ascend/cann   # 按实际 CANN 路径修改
   make
   ```
2. 在 NPU 运行环境执行 `output/add_custom_test`，期望输出：
   `workspace size: 0` 与 `test pass`。

## 7. 约束与说明

- 仅支持 2 维 shape 且 `x`、`y` 同 shape（规格要求；InferShape/TilingFunc 中校验）；
- 仅支持 float16 / ND；
- `BLOCK_DIM = 8`：若后续移植到 AIV 核数少于 8 的芯片，需下调
  `op_host/add_custom.cpp` 中的 `BLOCK_DIM`；
- 输入为有限实数即可；float16 的精度/范围由数据类型本身决定。
