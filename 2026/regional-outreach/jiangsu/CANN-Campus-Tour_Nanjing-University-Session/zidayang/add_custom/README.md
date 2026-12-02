# add_custom 算子

基于 **Ascend C** 实现的逐元素加法算子：`z = x + y`。

## 1. 算子规格

| 项目 | 值 |
|---|---|
| 算子名称 | `add_custom` |
| 数学公式 | `z = x + y`（逐元素加法） |
| 输入 | `x`、`y`：`float16`，格式 `ND`，shape 2 维 `[N2, N1]` |
| 输出 | `z`：`float16`，格式 `ND`，shape 2 维 `[N2, N1]` |
| 编程语言 | Ascend C |

## 2. 目录结构（标准布局）

```
add_custom/
├── build.sh                 # 构建入口（host CMake + kernel ccec）
├── CMakeLists.txt           # 顶层 CMake（op_host tiling 库）
├── README.md                # 本文件
├── scripts/
│   ├── build_kernel.sh      # ccec 编译 kernel 脚本
│   └── clean.sh             # 清理构建产物
├── op_host/
│   ├── add_custom.json      # 算子定义（OpDef）
│   ├── add_custom_tiling.h  # tiling 数据结构（host/device 共用）
│   └── add_custom_tiling.cpp
└── op_kernel/
    └── add_custom.asc       # Ascend C kernel（核心实现）
```

## 3. 并行设计

### 3.1 多核切分
- ND 格式 2 维张量按 1 维展平，共 `totalLength = N2 * N1` 个元素；
- 均分给 `GetBlockNum()` 个 AI Core，每核长度 `blockLength = ceil(totalLength / coreNum)`，
  再向上对齐到 **32 字节（16 个 half 元素）**，保证每核 GM 起始地址满足 `DataCopy` 的 32 字节对齐约束；
- 每核处理区间 `[coreIdx * blockLength, min((coreIdx+1) * blockLength, totalLength))`。

### 3.2 核内切块 + 双缓冲流水
- 每核内按 `TILE_LENGTH = 256` 个元素（512 字节）切块；
- 输入/输出队列各配 `BUFFER_NUM = 2` 份片上缓冲（双缓冲），
  `CopyIn / Compute / CopyOut` 三级流水借助 TQue 队列同步重叠执行；
- 末核、末块的实际长度按 `totalLength` 截断（`GetTileLen`），
  因此**任意** `[N2, N1]` 均可处理，无整除约束。

### 3.3 使用的 Ascend C 接口

| 接口 | 用途 |
|---|---|
| `TPipe` / `pipe.InitBuffer` | 片上内存管理 |
| `TQue<TPosition::VECIN/VECOUT, N>` | 队列同步（双缓冲） |
| `GlobalTensor<half>` / `SetGlobalBuffer` | GM 地址与长度设置 |
| `LocalTensor` / `AllocTensor` / `FreeTensor` | 片上 Tensor 生命周期 |
| `DataCopy` | GM ↔ Local 数据搬运 |
| `AscendC::Add` | 矢量加法计算 |
| `GetBlockIdx` / `GetBlockNum` | 多核切分 |
| `EnQue` / `DeQue` | 队列进出 |
| `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)` | 声明为 Vector 核 kernel |

## 4. 构建

前置条件：Linux 环境 + CANN 开发环境（含 `ccec` 编译器）+ cmake。

```bash
export ASCEND_HOME=/usr/local/Ascend/ascend-toolkit/latest
cd add_custom
./build.sh                        # 默认芯片 ascend910b
DEVICE_NAME=ascend310b3 ./build.sh  # 指定其他芯片型号
```

构建产物：

| 产物 | 说明 |
|---|---|
| `build/host/lib/libadd_custom_tiling.so` | host 侧 tiling 库（CMake 构建） |
| `build/kernel/add_custom.o` | kernel 目标文件（ccec 编译） |

清理：`bash scripts/clean.sh`

> 说明：`scripts/build_kernel.sh` 中 ccec 的默认路径为
> `$ASCEND_HOME/tools/ccec_compiler/ccec`，随 CANN 版本可能略有差异，
> 找不到时按实际安装位置调整该脚本即可。

### 部署注意（算子适配器路径）
- 算子定义见 `op_host/add_custom.json`；
- 当前 kernel 入口采用 *tiling 结构体按值传递* 形式
  `add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, AddCustomTilingData tiling)`，
  与 CANN 官方文档 Add 算子样例一致；
- 若通过算子适配器正式部署，需将入口改为
  `add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tiling)`，
  并在函数体内以 `(const AddCustomTilingData *)tiling` 读取 tiling 数据
  （tiling 为 GM 地址），其余逻辑不变。

## 5. 验证状态

- 本代码在当前环境（Windows，无 CANN 工具链、无昇腾硬件）
  **未完成编译与运行验证**；API 用法已对照 CANN 官方文档 Add 算子样例及
  多个开源 Ascend C 样例逐条核对，shell 脚本已通过语法检查。
- 请在 CANN 开发环境（或昇腾云沙箱）中执行 `./build.sh` 完成编译，
  并自行组织数据验证算子正确性（按需求本项目不附带测试代码）。
