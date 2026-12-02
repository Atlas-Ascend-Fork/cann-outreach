# AddCustom 算子（Ascend C）

## 1. 算子定义

| 项目 | 取值 |
| --- | --- |
| 算子名称 | `add_custom`（OpType：`AddCustom`） |
| 功能 | 对输入 `x`、`y` 逐元素相加，输出 `z` |
| 数学公式 | `z = x + y` |
| 输入 | `x`、`y`，形状 `[N2, N1]`，数据类型 `float16`，格式 `ND` |
| 输出 | `z`，形状 `[N2, N1]`，数据类型 `float16`，格式 `ND` |
| 实现框架 | Ascend C（Kernel 侧）+ 自定义算子框架（Host 侧 tiling / 注册） |

## 2. 目录结构

```
add_custom
├── op_host
│   ├── add_custom.cpp          # Host 侧：tiling、InferShape、算子注册
│   └── add_custom_tiling.h     # Host/Kernel 共享的 TilingData 结构
├── op_kernel
│   └── add_custom.cpp          # Kernel 侧：Ascend C 计算实现
├── add_custom_proto.json       # msopgen 算子原型（fp16 / ND / [N2,N1]）
├── build.sh                    # 工程生成后的构建安装脚本
├── testcases
│   └── test_add_custom.py      # 精度对比测试
└── README.md
```

`op_host`、`op_kernel` 的目录形态与 `msopgen` 生成的工程一致，可直接放入自定义算子工程使用。

## 3. 实现说明

### 3.1 Kernel 侧（op_kernel/add_custom.cpp）

- 按 `[N2, N1]` 展平为 `totalLength = N2 * N1` 的一维序列处理，逐元素加法与维度无关。
- 多核并行：依据 tiling 下发的 `coreDataNum` / `lastCoreNum`，每个 AI Core 处理一段连续数据，`coreOffset = blockIdx * coreDataNum`。
- 单核内按 `tileLength` 分块，`TQue` 采用 `BUFFER_NUM = 2` 双缓冲实现搬运与计算流水。
- 非对齐数据处理：GM ↔ UB 使用 `DataCopyPad`，尾块按实际字节数搬运，并在 `DataCopyPadExtParams` 中补齐 0，避免越界与脏数据。
- 计算使用高阶 API `Add`，计算长度向上对齐到 `ALIGN_NUM = 16`（float16 下 32B），padding 区为 0，不影响有效结果。
- 写回仅写入实际字节数，保证输出长度与 `[N2, N1]` 严格一致。

### 3.2 Host 侧（op_host/add_custom.cpp）

- `InferShape`：输出形状直接继承输入 `x` 的形状。
- `TilingFunc`：
  - 校验输入为 2 维，取 `N2`、`N1` 计算 `totalLength`。
  - 依据 `PlatformAscendC::GetCoreNumAiv()` 获取 AI Vector Core 数量，按核均分数据；核数不超过元素总数，空 tensor 直接返回。
  - 依据 UB 容量与 `BUFFER_NUM` 计算每块最大元素数 `maxTileLength` 并向下对齐到 16。
  - 下发 `totalLength / coreDataNum / lastCoreNum / tileLength`，并设置 `BlockDim` 与 workspace（本算子不需要额外 workspace）。
- 注册：`IMPL_OP_INFERSHAPE(AddCustom)`、`IMPL_OP_OPTILING(AddCustom)`。

### 3.3 TilingData（op_host/add_custom_tiling.h）

通过 `BEGIN_TILING_DATA_DEF` 宏定义 `AddCustomTilingData`，字段为
`totalLength`、`coreDataNum`、`lastCoreNum`、`tileLength`，Host 与 Kernel 共享同一布局。

## 4. 生成与构建

> 以下命令需在安装了 CANN Toolkit 的昇腾环境执行，且 `set_env.sh` 已 source。

### 4.1 使用 msopgen 生成工程骨架

```bash
msopgen gen -i add_custom_proto.json -c ai_core-<soc_version> -lan cpp -out ./add_custom_gen
```

- `<soc_version>` 需与目标硬件一致，例如 `Ascend910B4`、`Ascend310P3` 等，可用 `npu-smi info` 查询。
- 生成后，将本仓库 `op_host/add_custom.cpp`、`op_host/add_custom_tiling.h`、`op_kernel/add_custom.cpp` 覆盖到生成工程对应目录；若需 aclnn/Torch 直调，可在生成时追加 `-aclnn` 相关参数。

### 4.2 编译安装

```bash
cd add_custom_gen
./build.sh
```

或使用本仓库的 `build.sh`（在已由 msopgen 生成 CMake 工程的目录内执行 `cmake .. && make install`）。

编译产物位于工程的 `output/` 目录，设置为自定义算子包：

```bash
source output/custom_opp_*.run --install
```

（具体包名以实际生成结果为准。）

## 5. 测试

```bash
python3 -m pytest testcases/test_add_custom.py -v
```

测试覆盖对齐与非对齐形状（如 `[1,16]`、`[1,17]`、`[33,257]`），以 `float32` 计算参考值后转 `float16` 对比，容差 `rtol=1e-2, atol=1e-2`。

说明：`npu_add_custom` 通过 `torch.ops.npu.add_custom` 调用。若未生成 aclnn / Torch 适配接口，请按实际生成的接口名替换该调用（或改用 aclnn 直调）。

## 6. 注意事项

- `DataCopyPad` 需要 CANN 6.3 及以上版本；若使用更早版本，需改为按 32B 对齐的 `DataCopy` 并自行补齐尾块。
- `ALIGN_NUM = 16` 对应 float16 的 32B 对齐；若后续扩展数据类型，需按 `32 / sizeof(dtype)` 同步调整。
- Host 侧 `TilingFunc` 按静态 shape 计算；若需支持动态 shape，应在编译时开启动态 shape 选项并在 `TilingFunc` 中处理可推导维度。
- `tileLength` 的取值需保证 `3 * BUFFER_NUM * tileLength * sizeof(half) <= UB`，当前已按 UB 自动计算，并对齐到 16 个元素。
- Kernel 侧 `#include "add_custom_tiling.h"` 依赖 kernel 编译的 include 路径包含 `op_host`（msopgen 生成的工程默认满足）。若编译报找不到头文件，可改为相对路径 `#include "../op_host/add_custom_tiling.h"`，或将该头文件一并放入 `op_kernel` 目录。