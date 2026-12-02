# AddCustom 自定义算子（AscendC）

基于 CANN（AscendC 框架）开发的 2D broadcast 逐元素加法算子：`z = x + y`。

## 算子规格

| 项 | 说明 |
|---|---|
| 输入 | `x`：`[Hx, Wx]`，`y`：`[Hy, Wy]`，float16，Format=ND |
| 输出 | `z`：`[H, W]`，float16，Format=ND，`H = max(Hx, Hy)`，`W = max(Wx, Wy)` |
| broadcast 规则 | 每一维：二者相等，或其中一方为 1 |
| 约束 | `W` 必须是 16 的倍数（32 字节对齐搬运）；仅支持静态 shape |
| 支持形态示例 | `[8,2048]+[8,2048]`、`[1,2048]+[8,2048]`、`[8,1]+[8,2048]`、`[8,1]+[1,2048]` |

## 目录结构

```
add_custom/
├── CMakeLists.txt            # 顶层工程（npu_op_package 声明）
├── build.sh                  # 一键编译脚本
├── README.md
├── op_host/
│   ├── CMakeLists.txt        # aclnn 代码生成 + Tiling 库
│   └── add_custom.cpp        # 原型注册、Shape/DataType 推导、Tiling 实现
├── op_kernel/
│   ├── CMakeLists.txt        # AscendC 核函数编译
│   ├── add_custom.cpp        # 核函数实现（broadcast + 双 buffer 流水）
│   └── add_custom_tiling.h   # Host/Kernel 共享 Tiling 数据结构
├── scripts/
│   ├── gen_data.py           # 测试数据生成（input/*.bin + golden）
│   └── verify_result.py      # 结果验证（output/*.bin 对 golden）
└── AddCustomTest/
    ├── CMakeLists.txt        # 验证工程
    └── main.cpp              # 4 种 broadcast 用例端到端验证（可加载 input/*.bin，结果落盘 output/*.bin）
```

## 环境要求

- 昇腾 AI 处理器（默认目标 **Ascend 910B / Atlas A2 系列**）
- CANN 9.x（CANN Kit，提供 `npu_op_*` CMake 接口），已安装并执行过 `set_env.sh`
- CMake ≥ 3.19、GCC/G++ ≥ 7.5、Python（含 numpy）、Make

> 若使用其他芯片（如 Atlas A3），需同步修改两处目标名（见下文"更换构建目标"）。

## 编译

```bash
cd add_custom
./build.sh          # 或手动执行下面两条
# cmake -S . -B build -DASCEND_SOC_SERIES=ascend910b
# cmake --build build --target binary package --parallel 8
```

编译成功后产物为 `build/custom_opp_*.run`。

### 更换构建目标

1. `CMakeLists.txt` 中 `set(ASCEND_SOC_SERIES "ascend910b" ...)`；
2. `op_host/add_custom.cpp` 中 `#define ADD_CUSTOM_SOC_SERIES "ascend910b"`；
3. 两处取值必须一致；若芯片每 AI Core 向量单元数不是 24，同步修改 `optiling::NUM_BLOCKS`。

## 部署

```bash
./build/custom_opp_*.run
# 算子库安装到 $ASCEND_OPP_PATH/vendors/customize/

export LD_LIBRARY_PATH=$ASCEND_OPP_PATH/vendors/customize/op_api/lib/:$LD_LIBRARY_PATH
```

## 验证

**方式一：内存数据（无需额外步骤）**

```bash
cd AddCustomTest
mkdir -p build && cd build
cmake ../ -DCMAKE_SKIP_RPATH=TRUE -DCANN_INSTALL_PREFIX=/usr/local/Ascend/cann
make
cd ..
./output/execute_add_op
# 全部用例通过时输出：
# case 1 same  [8,2048]+[8,2048]: PASS
# ...
# test pass
```

**方式二：scripts 数据文件（官方样例流程）**

```bash
cd add_custom
python3 scripts/gen_data.py    # 生成 input/{case1..case4}_{x,y,golden}.bin

cd AddCustomTest
mkdir -p build && cd build
cmake ../ -DCMAKE_SKIP_RPATH=TRUE -DCANN_INSTALL_PREFIX=/usr/local/Ascend/cann
make
cd ..
ADD_CUSTOM_DATA_DIR=input ADD_CUSTOM_OUTPUT_DIR=output \
    ./AddCustomTest/output/execute_add_op   # 加载 input 数据，结果落盘 output/
python3 scripts/verify_result.py            # 比对 output/*.bin 与 golden
```

> C++ 程序在数据文件存在时自动加载 `input/{id}_x.bin` / `{id}_y.bin`
> （目录由环境变量 `ADD_CUSTOM_DATA_DIR` / `ADD_CUSTOM_OUTPUT_DIR` 指定，默认 `./input` / `./output`），
> 并把结果写入 `output/{id}.bin`；数据文件不存在时自动内存生成小整数并做原位严格比对。

## 调用示例（aclnn 单算子接口）

```cpp
#include "aclnn_add_custom.h"

// xTensor/yTensor/zTensor 为 aclCreateTensor 创建的 aclFloat16 ND 张量
uint64_t workspaceSize = 0;
aclOpExecutor *executor = nullptr;
aclnnAddCustomGetWorkspaceSize(xTensor, yTensor, zTensor, &workspaceSize, &executor);
// 申请 workspace（本算子返回 0，可不申请）
aclnnAddCustom(workspace, workspaceSize, executor, stream);
```

## 实现要点

### Tiling 设计

- 输出 `[H, W]` 按 **行 × 列块** 二维切分，每列块 `BLOCK_DIM = 1024` 个 fp16 元素（2KB）；
- 总 tile 数 `tileNum = H × ceil(W/1024)`，第 `b` 号 block 处理 `t = b, b+blockNum, ...`（stride 方式，24 个向量核并行）；
- 最后一个列块按 `lastColCount`（16 的倍数）处理，避免越界。

### 标量 broadcast 处理（输入连续维为 1）

以 `x = [H, 1] + y = [H, W]` 为例，某 tile 处理输出第 `row` 行：

1. MTE2 搬运包含 `x[row]` 的 **32B 对齐块**（16 个元素，块首地址天然 32B 对齐）；
2. V 阶段用 S pipe **标量读出**目标元素 `x[row % 16]`；
3. `asc_duplicate` 将该标量扩展为整块（`tileLen` 个元素）；
4. `asc_add` 与 y 的对应块逐元素相加。

> 不使用 `ShiftLeft` 做元素选择，是因为其不支持 half（fp16）数据类型；
> 32B 块越尾读取是安全的——CANN 对算子 tensor GM 按 512B 对齐并补齐。

### 流水与同步

- Ping/Pong **双 buffer**：MTE2 搬入下一块与 V 计算当前块、MTE3 搬出上一块重叠执行；
- `asc_lock/asc_unlock` 互斥锁管理三个 pipe 的顺序关系：
  - 锁 0/1（输入组）：MTE2 写完 x/y → V 才能读；V 读完 → 下一轮 MTE2 才能写同组；
  - 锁 2/3（输出组）：V 写完 z → MTE3 才能搬出；MTE3 搬完 → 下一轮 V 才能写同组。

### UB 占用

2 组 × 5 块（`xTile/yTile/zTile/xFull/yFull`）× 2KB = **20KB**（910B 单核 UB 足够）。

## 已知限制

1. 仅支持 **float16**、**ND** 格式、**2D** 输入（其他组合在 InferShape 阶段直接失败）；
2. `W` 非 16 倍数、动态 shape、broadcast 不兼容的 shape 均返回失败（`GRAPH_FAILED`）；
3. 默认目标芯片为 ascend910B，换芯片需按"更换构建目标"一节修改；
4. `asc_lock/asc_unlock` 同步接口依赖 Atlas A2/A3 系列产品，其他产品需改用 `asc_sync_notify/asc_sync_wait` 等价实现。

## 常见问题

| 现象 | 处理 |
|---|---|
| `find_package(ASC REQUIRED)` 失败 | 未加载 CANN 环境，先执行 `source .../set_env.sh` |
| 运行时报 `libcust_opapi.so` 找不到 | 设置 `LD_LIBRARY_PATH`（见"部署"） |
| aclnnAddCustom 返回参数错误 | 检查 shape 是否满足 broadcast 规则、`W % 16 == 0`、dtype 是否 fp16 |
