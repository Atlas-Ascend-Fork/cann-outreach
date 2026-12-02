# AddCustom 算子（Ascend C）

基于 Ascend C 编程语言实现的逐元素加法算子：对两个 float16 张量 `x`、`y` 做逐元素相加，输出结果张量 `z`。

$$
z = x + y
$$

## 1. 算子说明

| 项 | 内容 |
| --- | --- |
| 算子名称 | `AddCustom`（OpDef 注册名，也是算子类型名） |
| 数学表达式 | `z = x + y` |
| 输入 `x` | 张量，形状 `[N2, N1]`，数据类型 `float16`，数据格式 `ND`，必选 |
| 输入 `y` | 张量，形状 `[N2, N1]`，数据类型 `float16`，数据格式 `ND`，必选 |
| 输出 `z` | 张量，形状 `[N2, N1]`，数据类型 `float16`，数据格式 `ND` |
| 形状约束 | 仅支持 2 维；`x`、`y` 形状必须完全一致（**不做广播**） |
| 计算方式 | 张量按 ND 连续排布，逐元素算子与维度语义无关，Kernel 侧按 `N2 * N1` 的一段连续内存处理 |
| workspace | 不使用（Host 侧申请大小为 0） |

Host 侧同时完成形状推导与数据类型推导：输出 `z` 的形状、dtype 均与输入 `x` 一致。

## 2. 目录结构

```
add_custom/
├── build.sh                         构建入口：环境检查 -> cmake 配置 -> 编译 -> 打包
├── CMakeLists.txt                   顶层构建配置（find_package(ASC) + 算子包定义）
├── README.md
├── op_host/                         Host 侧：算子原型、形状推导、Tiling
│   ├── CMakeLists.txt
│   ├── add_custom.cpp               OpDef 注册 + InferShape / InferDataType + Tiling 入口
│   ├── add_custom_tiling.h          Tiling 约束常量与计算接口
│   └── add_custom_tiling.cpp        Tiling 切分算法实现（纯函数，不依赖框架上下文）
├── op_kernel/                       Kernel 侧：Ascend C 核函数
│   ├── CMakeLists.txt
│   ├── add_custom.cpp               核函数入口 + KernelAddCustom 类（CopyIn/Compute/CopyOut）
│   └── add_custom_tiling_data.h     TilingData 结构（Host 与 Kernel 共享的布局约定）
└── scripts/                         辅助与验证脚本
    ├── check_env.sh                 CANN 环境自检
    ├── gen_test_data.py             生成输入 bin、golden 结果、atc 单算子描述 json
    ├── acl_runner.cpp               ACL 执行器：加载 om，喂入 bin，导出结果 bin
    ├── verify_output.py             输出与 golden 的逐元素比对
    └── run_add_custom.sh            端到端验证编排
```

构建产物目录 `build/`、`build_out/` 由脚本在编译/验证时生成，不属于工程源码。

## 3. 适用环境

| 项 | 要求 |
| --- | --- |
| 硬件 | Ascend910B 系列（算子原型中 `AddConfig("ascend910b")`，AICore 架构 `dav-2201`） |
| CANN | 已安装 Ascend C 开发套件，`find_package(ASC)` 可用（CANN 8.x 及以上验证过该宏集） |
| 环境变量 | `source ${ASCEND_HOME_PATH}/set_env.sh` |
| 构建工具 | CMake ≥ 3.16、GCC ≥ 9（C++17） |
| 验证依赖 | Python 3 + numpy、`atc`（生成单算子 om）、可用的 NPU 设备 |

`build.sh --list-socs` 可查看脚本登记的 SOC。若要扩展到 `ascend910_93` 等其它型号，需同时
在 `op_host/add_custom.cpp` 的 `AICore().AddConfig(...)` 中追加对应配置。

## 4. 编译

```bash
# 1) 配置 CANN 环境
source /usr/local/Ascend/ascend-toolkit/set_env.sh     # 路径按实际安装调整

# 2) 编译（默认 ascend910b）
cd add_custom
bash build.sh

# 常用参数
bash build.sh --soc=ascend910b3 -j8     # 指定 SOC 与线程数
bash build.sh --make_clean              # 清理 build/ 与 build_out/
bash build.sh --install                 # 编译后安装算子包（写入 CANN 的 opp/vendors）
bash build.sh --help                    # 全部参数
```

`build.sh` 实际执行三步：

1. `cmake -DASCEND_COMPUTE_UNIT=<soc> ..`（配置）
2. `cmake --build . --target all binary package`（Host 库 + Kernel 二进制 + 打包）
3. 校验产物存在性：Kernel `.o` 与 `build/custom_opp_*.run`

产物清单：

| 产物 | 说明 |
| --- | --- |
| `build/cust_opmaster_rt2.0.so` | Tiling 库（`npu_op_library(cust_optiling TILING ...)`） |
| `build/libcust_opsproto_rt2.0.so` | 算子原型库（`npu_op_library(cust_op_proto GRAPH ...)`） |
| `build/op_kernel/ascendc_kernels/binary/<soc>/*.o` | Ascend C 核函数二进制 |
| `build/custom_opp_<platform>.run` | 可安装算子包（含 Kernel 二进制、Tiling 库、算子原型库） |

也可以不经过 `build.sh` 直接调 CMake（需自行指定 SOC）：

```bash
mkdir -p build && cd build
cmake -DASCEND_COMPUTE_UNIT=ascend910b ..
cmake --build . --target all binary package -- -j8
```

注意：只执行 `make` 不会产出 Kernel 二进制，必须显式构建 `binary` / `package` 目标。

## 5. 验证方法

### 5.1 一键验证

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash build.sh --install                     # 首次需要安装算子包
bash scripts/run_add_custom.sh              # 构建 -> 造数 -> atc -> 执行 -> 比对
```

常用参数：`--n2/--n1` 改形状、`--skip-build` 复用产物、`--skip-atc` 复用已有 om、
`--atol/--rtol` 调容差。

### 5.2 分步验证

```bash
# ① 环境自检（缺什么会标 [MISS]）
bash scripts/check_env.sh

# ② 生成测试数据：input_x.bin / input_y.bin / golden_z.bin / meta.json / 单算子描述 json
python3 scripts/gen_test_data.py --n2 32 --n1 64 --outdir build_out/data

# ③ 生成单算子 om（需要算子包已安装）
atc --singleop=build_out/data/add_custom_singleop.json \
    --output=build_out/om --soc_version=Ascend910B1 --log=error

# ④ 编译并运行 ACL 执行器（om 输入输出均为原始 bin）
eval "$(bash scripts/check_env.sh --print-env)"
g++ -std=c++17 -O2 scripts/acl_runner.cpp -o build_out/bin/acl_runner \
    -I"${ACL_INC_DIR}" -L"${ACL_LIB_DIR}" -lascendcl
LD_LIBRARY_PATH="${ACL_LIB_DIR}:${LD_LIBRARY_PATH}" build_out/bin/acl_runner \
    build_out/om/AddCustom_*.om build_out/data/input_x.bin build_out/data/input_y.bin \
    build_out/data/output_z.bin

# ⑤ 精度比对
python3 scripts/verify_output.py build_out/data/output_z.bin build_out/data/golden_z.bin \
    --meta build_out/data/meta.json
```

### 5.3 判定标准

逐元素判据：`|z - golden| <= atol + rtol * |golden|`，默认 `atol = rtol = 1e-3`。

float16 只有 11 位有效位，1.0 附近的最小间隔为 `2^-11 ≈ 4.9e-4`，单次加法的舍入误差在
这个量级；golden 由 `float32` 精确求和后一次舍入回 `float16` 得到，与 AI Core 上 fp16
加法的舍入结果一致，因此用 1e-3 的容差既能容纳舍入，又能抓住真实的计算错误。

`verify_output.py` 不通过时会打印首个不匹配样本的下标、实测值、golden 值与差值，并按以下
顺序给排查方向：输入 bin 与 shape 是否匹配 → 核间切分是否重叠/遗漏 → 尾块是否被截断。

## 6. 实现要点

### 6.1 Tiling 切分

Tiling 计算抽成纯函数 `CalcAddCustomTiling()`（`op_host/add_custom_tiling.cpp`），
与框架上下文解耦，便于单独推演：

| 步骤 | 规则 | 目的 |
| --- | --- | --- |
| ① 选核数 | `ceil(totalLength / 4096)`，再与平台 AIV 核数取小 | 数据量小时不硬拆核，避免调度开销大于计算 |
| ② 定每核长度 | `ceil(totalLength / 核数)` 后向上对齐到 16 个元素（32B） | 第 i 核起始下标 `i * blockLength` 必为 16 的倍数，GM 地址天然 32B 对齐 |
| ③ 收敛核数 | 用对齐后的长度重算 `ceil(totalLength / blockLength)` | 长度对齐会变大，实际核数可能少于第 ① 步 |
| ④ 定搬运长度 | `min(每核长度, 8192)` 并对齐到 32B | 单次搬运 ≤ 16KB，兼顾 UB 占用与流水粒度 |

单核处理量 `blockLength`、单次搬运量 `tileLength`、循环次数 `tileNum` 一并写入
`AddCustomTilingData` 传给 Kernel，Kernel 侧不再做任何规模决策。

### 6.2 Kernel 侧

- **核间切分**：每核从 `GetBlockIdx() * blockLength` 开始，实际长度
  `min(blockLength, totalLength - start)`；末核数据不足 `blockLength` 时循环内提前 `break`，
  数据量小于核数时多余核直接返回。
- **尾块处理**：`CopyIn`/`CopyOut` 使用 `DataCopyPad`，`blockLen` 以字节给出，天然支持
  末块长度不是 32B 整数倍的情况；补齐部分落在已分配的 UB buffer 内，不会被写出。
- **计算对齐**：向量 `Add` 参与计算的元素数向上对齐到 32B（`HALF_PER_ALIGN = 16`），
  多算出的尾部元素结果被 `CopyOut` 按真实长度丢弃。
- **双缓冲**：`TQue` 深度为 2，`CopyIn` / `Compute` / `CopyOut` 通过队列自动流水。
- **UB 占用**：3 个队列 × 2 块 × `tileLength` × 2B，`tileLength = 8192` 时为 96KB。

### 6.3 Host 侧

- 规格校验集中在 `TilingFunc`：维度必须为 2、各维大于 0、`x`/`y` 形状一致，任一不满足直接
  返回 `GRAPH_FAILED`。
- 平台核数通过 `platform_ascendc::PlatformAscendC::GetCoreNumAiv()` 获取，取不到时退化为单核。
- TilingData 写入后显式调用 `SetDataSize(sizeof(AddCustomTilingData))`，避免部分版本不自动
  推导有效长度。

## 7. 已知限制

1. 仅支持 `float16`；扩展到 `float32` 需同时改算子原型的 `DataType`、`ADD_CUSTOM_ELEM_ALIGN`
   （`32 / 4 = 8`）与 golden 生成脚本的 dtype。
2. 仅支持 2 维、`ND`、连续内存；非连续输入依赖原型上的 `AutoContiguous()` 先做搬运。
3. 不做广播，`x`/`y` 形状必须一致。
4. 算子原型只登记了 `ascend910b`，其它 SOC 需追加 `AddConfig`。
5. 未提供 ACLNN 接口（`op_api/`）：本工程的验证走「atc 单算子 om + ACL 执行」路径。若需要
   `aclnnAddCustom`，需新增 `op_api/` 目录（`aclnn_add_custom.cpp` + `add_custom.cpp`），并在
   `op_host/CMakeLists.txt` 中补 `npu_op_library(cust_opapi ACLNN ...)` 与对应的
   `npu_op_package_add`。
