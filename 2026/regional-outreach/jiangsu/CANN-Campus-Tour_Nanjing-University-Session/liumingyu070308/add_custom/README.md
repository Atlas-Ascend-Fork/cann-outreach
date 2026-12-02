# add_custom 自定义算子

基于 Ascend C（TBE 自定义算子开发范式）实现的逐元素加法算子，目标芯片 `ascend910b`。

## 1. 算子定义

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom` |
| 功能描述 | 对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z` |
| 数学公式 | `z = x + y` |
| 输入 | `x`：2 维 `[N2, N1]`，float16，ND |
| 输入 | `y`：2 维 `[N2, N1]`，float16，ND |
| 输出 | `z`：2 维 `[N2, N1]`，float16，ND |
| 数据格式 | ND |
| 数据类型 | float16 |

## 2. 文件结构

```
add_custom/
├── CMakeLists.txt                  # 顶层构建脚本（npu_op_package）
├── README.md
├── op_host/                        # Host 侧
│   ├── CMakeLists.txt              # tiling 动态库 + aclnn 动态库构建
│   └── add_custom.cpp              # OpDef 注册、InferShape/InferDataType、TilingFunc
└── op_kernel/                      # Kernel 侧
    ├── CMakeLists.txt              # kernel 动态库构建
    ├── add_custom.cpp              # 核函数 add_custom（双缓冲 DataCopy + 向量 Add）
    ├── add_custom_tiling.h         # Tiling 结构体 AddCustomTilingData
    └── tiling_key_add_custom.h     # TilingKey 模板参数（float16）
```

## 3. 实现说明

### 3.1 Kernel 侧（op_kernel/add_custom.cpp）

- **分核策略**：总元素数 `totalLength = N2 * N1` 均分给 `BLOCK_DIM = 8` 个 AIV 核，每核处理 `blockLength` 个元素。
- **双缓冲流水线**：每核内数据再均分为 `tileNum * BUFFER_NUM` 个小块（`tileNum = 8`、`BUFFER_NUM = 2`），GM↔UB 搬运（`DataCopy`）与向量计算（`AscendC::Add`）通过 `TQue` 双缓冲流水重叠，降低 HBM 访问延迟影响。
- **数据流**：
  1. `CopyIn`：本块 `x`、`y` 从 GM 搬运至 UB（VECIN 双缓冲）；
  2. `Compute`：`AscendC::Add(zLocal, xLocal, yLocal, tileLength)` 完成 `z = x + y`；
  3. `CopyOut`：结果 `z` 写回 GM（VECOUT 双缓冲）。
- 逐元素运算对 2 维张量直接按一维元素流处理，ND 格式下无转置开销。

### 3.2 Host 侧（op_host/add_custom.cpp）

- `TilingFunc`：读取输入 `x` 的 2 维 shape `[N2, N1]`，填充 `AddCustomTilingData{totalLength, tileNum}`，设置 `SetBlockDim(8)`，workspace 为 0。
- `InferShape`：校验输入为 2 维，输出 `z` 的 shape 与输入 `x` 一致。
- `InferDataType`：输出数据类型与输入 `x` 一致（float16）。
- `OpDef`（`AddCustom`）：注册输入/输出（x、y 入，z 出），数据类型 `float16`、格式 `ND`，绑定 Tiling 函数，配置 `ascend910b`。

## 4. 约束

- 总元素数 `N2 * N1` 需能被 `BLOCK_DIM × TILE_NUM × BUFFER_NUM = 8 × 8 × 2 = 128` 整除（即 `N2 * N1` 为 128 的倍数），否则尾部元素不会被处理。
- 输入 `x` 与 `y` 必须同 shape、同数据类型（float16）。
- 仅支持 `ascend910b`。

## 5. 构建

依赖 CANN 工具链（已配置 `ASC` CMake 包，通常通过 `source <CANN_INSTALL_PATH>/set_env.sh`）。在算子根目录执行：

```bash
bash build.sh                 # 默认 ascend910b 构建
bash build.sh -j8             # 指定 8 编译线程
bash build.sh --make_clean    # 清理 build/ 与 build_out/
```

构建产物：

- kernel 二进制：`build/op_kernel/ascendc_kernels/binary/ascend910b/*.o`
- 算子安装包：`build/custom_opp_*.run`
