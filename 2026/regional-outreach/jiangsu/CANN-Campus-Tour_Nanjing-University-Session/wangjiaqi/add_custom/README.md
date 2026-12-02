# add_custom —— Ascend C 自定义算子工程

## 一、算子定义

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom`（OpType：`AddCustom`） |
| 功能 | 对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z` |
| 数学公式 | `z = x + y`（无其它属性） |
| 输入 | `x`、`y`：float16，ND |
| 输出 | `z`：float16，ND，shape 与 `x` 相同 |
| Shape | 2 维 `[N2, N1]`（实现按元素总数处理，兼容任意维度） |
| 数据类型 | `float16`（`DT_FLOAT16` / `ACL_FLOAT16`） |
| 数据格式 | `ND` |
| 开发框架 | Ascend C（CANN DDK / msOpGen 工程模式，aclnn 两段式单算子 API） |

## 二、工程结构

```
add_custom/
├── CMakeLists.txt            # 工程顶层 CMake（find_package(ASC) + npu_op_package）
├── build.sh                  # 算子工程编译 + 安装入口脚本
├── op_host/                  # Host 侧实现
│   ├── CMakeLists.txt
│   ├── add_custom.cpp        # 算子原型注册、Shape/类型推导、Tiling 实现
│   └── add_custom_tiling.h   # TilingData 定义（Host/Kernel 共用）
├── op_kernel/                # Kernel 侧实现（Ascend C）
│   ├── CMakeLists.txt
│   └── add_custom.cpp        # 核函数：CopyIn/Compute/CopyOut 三级流水
├── scripts/                  # 测试与验证脚本
│   ├── gen_data.py           # 生成测试数据 x.bin / y.bin / z.bin(golden)，float16
│   ├── create_onnx.py        # 生成 add_custom.onnx（可选）
│   ├── ut_add_custom.cpp     # Host 侧单元测试（aclnn 两段式接口调用 + golden 比对）
│   └── build_ut.sh           # 单元测试编译脚本
└── README.md
```

**需要开发/关注的文件**：`op_kernel/add_custom.cpp`（核函数）、`op_host/add_custom.cpp`
（原型注册 + Tiling）、`op_host/add_custom_tiling.h`（Tiling 数据结构）、`scripts/*`（测试）。
其余（CMake、构建脚本）来自官方模板，一般无需修改。

## 三、实现设计

### 3.1 Kernel 侧（`op_kernel/add_custom.cpp`）

遵循 Ascend C **矢量编程范式**：`CopyIn → Compute → CopyOut` 三级流水，
配合双缓冲（`TQue` 队列深度 2）实现数据搬运与计算的自动重叠：

- `CopyIn`：`DataCopy` 将 GM 上的 x、y 搬入 UB（`VECIN` 队列）；
- `Compute`：`AscendC::Add(zLocal, xLocal, yLocal, len)` 完成 `z = x + y`，结果入 `VECOUT` 队列；
- `CopyOut`：`DataCopy` 将 UB 上的 z 搬回 GM。

**多核并行与分块策略**（对任意 `totalLength` 均正确，且保证 32Byte 对齐）：

1. Host 侧 Tiling 通过 `SetBlockDim(blockNum)` 指定参与的 AI Core 数；
2. 每个 Core 负责一段连续区间，起点 `start = idx * alignedLen`，其中
   `alignedLen = ceil(ceil(totalLength / blockNum) / 16) * 16`
   （16 个 float16 元素 = 32Byte），保证各 Core 起始地址 32Byte 对齐；
3. 每个 Core 实际处理长度 `coreLen = min(alignedLen, totalLength - start)`，
   `start >= totalLength` 的 Core 自动为空（不处理）——天然覆盖“尾部元素”与
   “Core 数多于数据量”两种边界情况；
4. Core 内部按 `TILE_LEN = 512` 个元素逐 Tile 流水处理，最后一个 Tile 为尾部，
   `DataCopy` 自动处理不足 32Byte 的尾块。

> 说明：核函数入口参数顺序固定为 输入(`x`,`y`) → 输出(`z`) → `workspace` → `tiling`，
> 不可调换；`DTYPE_X/DTYPE_Y/DTYPE_Z` 由编译系统按算子原型注册的数据类型
> （本工程为 float16）自动定义。

### 3.2 Host 侧（`op_host/`）

- **TilingFunc**：由输入 `x` 的 shape 计算元素总数 `totalLength` 并写入 TilingData；
  按 `MAX_BLOCK_DIM = 8`（可上调至芯片 AI Core 总数）且每 Core 至少 16 个元素
  的原则决定 `blockNum`，`SetBlockDim(blockNum)` 下发；本算子不需要 workspace。
- **InferShape**：逐元素运算，输出 shape = 输入 shape。
- **InferDataType**：输出类型 = 输入类型（float16）。
- **算子原型注册**（`namespace ops`）：`x/y/z` 均为 `DT_FLOAT16` + `FORMAT_ND`，
  无自定义属性；`AICore().AddConfig(...)` 指定目标芯片。

## 四、编译与安装（需 Linux + CANN + NPU 环境）

> Windows 开发机无法直接编译 Ascend C 工程，请在昇腾 Linux 环境
> （Atlas 服务器 / 昇腾开发机 / 华为云沙箱）中执行以下步骤。

```bash
# 0. 加载 CANN 环境（默认 /usr/local/Ascend/cann，按实际修改）
source /usr/local/Ascend/cann/bin/setenv.bash

# 1. 进入工程目录，执行编译 + 安装
cd add_custom
./build.sh
```

编译成功后：
- `build_out/` 下生成 `.run` 算子安装包并自动安装到 CANN 算子库；
- 自动生成单算子 API 头文件 `aclnn_add_custom.h` 与动态库 `libcust_opapi.so`
  （位于算子包 `op_api` 目录 / `build_out/autogen`，供第五节单测使用）。

## 五、运行单元测试

```bash
# 1. 生成测试数据（默认 shape [4, 1024]，float16，输出到 ./data）
python3 scripts/gen_data.py data --shape 4,1024

# 2. 编译单元测试（自动搜索 aclnn_add_custom.h 与 libcust_opapi.so）
./scripts/build_ut.sh

# 3. 运行单元测试（在 NPU 上执行算子并与 golden 比对）
./scripts/ut_add_custom data --shape 4,1024
```

通过标准：NPU 输出与 golden（`z = x + y`，float16）逐元素误差均在容差内
（默认 `--tol 0.5`，float16 精度下足够），屏显 `[PASS] add_custom 测试通过`。

可用参数：
- `--shape N2,N1`：2 维形状（须与 `gen_data.py --shape` 一致）
- `--tol <float>`：float16 容差
- `--device <id>`：NPU 设备号

> 建议用“不整除”的形状多验证几组边界，例如 `--shape 3,33`、`--shape 1,17`，
> 以覆盖多核切分的尾部与空闲 Core 逻辑。

## 六、（可选）ONNX 模型

```bash
python3 scripts/create_onnx.py --shape 4,1024 --out add_custom.onnx
```

生成 `AddCustom` 节点（无属性）的 ONNX 模型。本布局为纯单算子（aclnn）工程，
不含框架插件目录；如需框架入图，需另行添加 ONNX 算子注册插件（onnx_plugin）。

## 七、切换目标芯片

默认目标芯片为 `kirinx90`。若需在其它昇腾芯片上编译，需**同步修改两处**：

1. `build.sh` 中 `-DASCEND_COMPUTE_UNIT=...` 的值（如 `ascend910b`、`ascend310p`）；
2. `op_host/add_custom.cpp` 中 `this->AICore().AddConfig(...)` 的芯片名。

同时确认 `build.sh` 中 `ASCEND_CANN_PACKAGE_PATH` 指向本机 CANN 安装路径
（默认取 `$ASCEND_HOME_PATH`）。

## 八、常见问题

| 现象 | 处理 |
| --- | --- |
| `build.sh` 报 `please set env` | 未加载 CANN 环境，先 `source .../bin/setenv.bash` 或设置 `ASCEND_HOME_PATH` |
| 找不到 `aclnn_add_custom.h` / `libcust_opapi.so` | 未执行算子编译安装，或安装目录非常规；`./scripts/build_ut.sh <include目录> <lib目录>` 手动指定 |
| 编译报芯片相关错误 | 按第七节核对两处芯片名是否一致、是否为目标环境支持的芯片 |
| 单测 FAIL 且 mismatch 集中在尾部 | 核对 `--shape` 是否与生成数据时的形状一致（最常见原因是两边 shape 不一致） |
