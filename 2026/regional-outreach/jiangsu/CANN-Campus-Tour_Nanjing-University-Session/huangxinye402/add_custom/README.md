# add_custom 自定义算子（Ascend C 实现）

## 1. 算子规格

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom`（OpType：`AddCustom`） |
| 功能 | 对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z` |
| 数学公式 | `z = x + y` |
| 输入 | `x`：2 维 `[N2, N1]`，`float16`，`ND`；`y`：2 维 `[N2, N1]`，`float16`，`ND` |
| 输出 | `z`：2 维 `[N2, N1]`，`float16`，`ND` |
| 数据格式 | ND（行优先 / N-D 布局） |
| 实现框架 | Ascend C（CANN，Vector 核，AIV 模式） |

## 2. 目录结构

```
add_custom/
├── README.md
├── build.sh                     # 编译脚本（npu-compiler / ascendc）
├── op_kernel/
│   ├── add_custom_tiling.h      # Tiling 数据结构（Host/Kernel 共用）
│   └── add_custom.cpp           # Ascend C 核函数实现（算子核心）
└── op_host/
    └── add_custom.cpp           # Host 侧：TilingFunc / InferShape / InferDataType
```

## 3. 实现说明

### 3.1 Kernel 侧（`op_kernel/add_custom.cpp`）

- **编程范式**：TPipe/TQue 三级流水 —— `CopyIn`（GM→UB）→ `Compute`（Vector Add）→ `CopyOut`（UB→GM）。
- **双缓冲**（`BUFFER_NUM = 2`）：DMA 搬运（MTE2/MTE3）与矢量计算（Vector 单元）重叠执行。
- **数据类型**：`half`（float16），队列按 `TILE_LENGTH * sizeof(half)` 字节分配。
- **多核并行**：Host 通过 `SetSimdNumBlocks` 决定核数；Kernel 内以 `GetBlockIdx() * numPerCore` 计算本核 GM 偏移，最后一个核处理余数部分。
- **单核切块**：本核数据按 `TILE_LENGTH = 256` 个元素（512 字节，满足 32B 对齐）切块，尾部不足一块的部分单独搬运与计算（`tailCount`）。
- **核函数入口**（框架参数顺序：输入、输出、workspace、tiling）：

  ```cpp
  extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                   GM_ADDR workspace, GM_ADDR tiling)
  ```

### 3.2 Tiling 策略（`op_host/add_custom.cpp` → `TilingFunc`）

| 字段 | 计算方式 |
| --- | --- |
| `totalLength` | `N2 × N1`（输入 shape 元素总数，由 `GetShapeSize()` 得到） |
| `blockNum` | `min(MAX_BLOCK_NUM=24, ⌈totalLength / 256⌉)`，保证每核至少处理 1 个 tile |
| `numPerCore` | `totalLength / blockNum` |
| `tailNumLastCore` | `totalLength − numPerCore × (blockNum − 1)`（吸收余数） |

Kernel 侧每核再按 `TILE_LENGTH = 256` 切块：`tileNum = ⌈本核长度 / 256⌉`，末块长度 `tailCount` 单独处理。

### 3.3 Shape / 类型推导（Host）

- `InferShape`：输出 `z` 的 shape 与输入 `x` 相同（`[N2, N1]`）。
- `InferDataType`：输出 `z` 与输入 `x` 相同（`float16`）。
- 算子原型的完整注册（OpDefProto）由算子开发平台自动生成；若本地 CANN 版本模板与 `op_host/add_custom.cpp` 中的推断函数签名存在差异，以平台生成文件为准。

## 4. 编译

需要已安装 **CANN 工具包（Linux）** 的环境（本目录在 Windows 上无法直接编译 npu 目标）。

```bash
cd add_custom
./build.sh                 # 默认 board：ascend910b
./build.sh ascend910       # 指定其他 board
```

- 依赖：`CANN_PATH` 或 `ASCEND_HOME_PATH` 已设置（脚本也会自动探测常见安装路径）。
- 产物：`build/op_kernel/add_custom.o`（Ascend C 编译后的核函数目标文件）。

若算子集成在**算子开发平台**（ACLNN 工程化算子）生成的工程中：直接用平台生成的 CMake / 构建流程编译，本目录下的 `op_kernel/`、`op_host/` 文件与平台模板同名，可直接替换模板中对应的实现文件。

## 5. 对齐与约束

- 输入/输出张量在 HBM 上的基址由 CANN 内存分配器保证 32 字节对齐；`TILE_LENGTH`（256 个 half = 512B）满足 32B 对齐，尾部 tile 由 `DataCopy` 按实际字节数搬运。
- 逐元素算子不改变 shape 与 layout：ND 格式下 2 维张量按 `N2 × N1` 元素线性化后分核、分块处理。
- 要求 `x`、`y` shape 相同；`totalLength == 0` 或超过 `uint32_t` 范围时，Host Tiling 阶段返回 `GRAPH_FAILED`。

## 6. Host 应用调用参考（调试 / 验证）

```cpp
#include "acl/acl.h"

// 1) 准备输入（以 float16 张量为例，N2 x N1）
uint32_t totalLen = N2 * N1;
half *xDev, *yDev, *zDev;
aclrtMalloc((void **)&xDev, sizeof(half) * totalLen, ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc((void **)&yDev, sizeof(half) * totalLen, ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc((void **)&zDev, sizeof(half) * totalLen, ACL_MEM_MALLOC_HUGE_FIRST);
// ... aclrtMemcpy 写入 x、y 数据 ...

// 2) 准备 Tiling 数据（与 TilingFunc 相同逻辑）并拷到设备
AddCustomTilingData tilingH;
tilingH.totalLength     = totalLen;
tilingH.blockNum        = /* min(24, (totalLen + 255) / 256) */;
tilingH.numPerCore      = totalLen / tilingH.blockNum;
tilingH.tailNumLastCore = totalLen - tilingH.numPerCore * (tilingH.blockNum - 1);
AddCustomTilingData *tilingDev;
aclrtMalloc((void **)&tilingDev, sizeof(AddCustomTilingData), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMemcpy(tilingDev, sizeof(AddCustomTilingData), &tilingH,
            sizeof(AddCustomTilingData), ACL_MEMCPY_HOST_TO_DEVICE);

// 3) 通过 <<<>>> 内核调用符启动（numBlocks 必须等于 tilingH.blockNum）
aclrtStream stream;
aclrtMallocHost((void **)&stream, 0);  // 示例：实际请通过 aclrtCreateStream 创建
add_custom<<<tilingH.blockNum, 0, stream>>>(
    (GM_ADDR)xDev, (GM_ADDR)yDev, (GM_ADDR)zDev,
    (GM_ADDR)nullptr /* workspace */, (GM_ADDR)tilingDev);
aclrtSynchronizeStream(stream);
```

> 正式集成建议走 **ACLNN 接口**（算子开发平台生成的 `op_api` / 注册产物），上述 `<<<>>>` 直接调用仅用于单算子调试与数值验证。

## 7. 验证建议

1. **数值验证**：取若干组 `[N2, N1]`（如 `[1, 2048]`、`[8, 2048]`、`[3, 1000]` 非对齐尾数、`[2, 257]` 小尺寸），Host 侧用 CPU `x + y` 结果与 NPU 输出逐元素比对（float16 下建议容差 `1e-3` 或按位一致）。
2. **边界**：`totalLength` 恰好为 `TILE_LENGTH` 整数倍 / 余 1 / 余 255；`blockNum` 取到上限 24 的情形。
3. **多核**：确认 `blockNum > 1` 时各核数据不重叠、不遗漏（首核偏移 0、末核含余数）。
