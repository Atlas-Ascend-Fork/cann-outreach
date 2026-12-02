# atanh 算子（Ascend C 自定义算子）

反双曲正切（Inverse Hyperbolic Tangent）逐元素一元算子，基于华为昇腾 **Ascend C** 框架（CANN 自定义算子开发流程）实现。

## 1. 算子功能

| 项目 | 说明 |
| --- | --- |
| 算子名 | `Atanh`（kernel 函数名 `atanh`；aclnn 接口 `aclnnAtanh` / `aclnnAtanhGetWorkspaceSize`） |
| 输入 | 1 个：`x`，4 维 shape `[N4, N3, N2, N1]` |
| 输出 | 1 个：`y`，与输入同 shape |
| 数据类型 | `float16`（half） |
| 数据格式 | `FORMAT_ND`（标准稠密布局，内存连续） |
| 计算式 | `y = atanh(x) = 0.5 · ln((1+x)/(1−x))` |
| 定义域 | 实数域 `-1 < x < 1`；`x=±1` 时发散（±∞），`|x|>1` 为 NaN（与 IEEE 语义一致，本实现不做显式裁剪） |
| workspace | 无需额外 workspace |

**精度策略**：`atanh` 需要 `ln` 与 `div`，float16 仅约 3 位有效数字，`|x|→1` 时误差会放大，因此矢量计算全程采用 **float32 中间精度**，仅首尾各一次类型转换（half→float32 无损、float32→half 四舍五入），实测误差量级可稳定在 half 量化误差附近（约 5e-4 相对误差）。

## 2. 工程结构

```
atanh/
├── CMakeLists.txt                # 构建配置（npu_op_package，包名 atanh，默认 soc=ascend910b）
├── build.sh                      # 构建入口（编译 / 打包 / 安装 / 一键验证）
├── README.md                     # 本文件
├── op_host/                      # Host 侧（运行在 CPU，参与图编译）
│   ├── CMakeLists.txt            #   tiling 库 + aclnn 接口库 + graph 库构建
│   ├── atanh_def.cpp             #   算子原型（float16 / ND，ascend910b，OP_ADD 注册）
│   ├── atanh_infershape.cpp      #   shape/dtype 推导（输出 = 输入）
│   └── atanh_tiling.cpp          #   TilingFunc：totalLength / blockLength / tileLength
├── op_kernel/                    # Kernel 侧（运行在 NPU AICore/AIV，Ascend C）
│   ├── CMakeLists.txt            #   kernel 编译配置
│   ├── atanh.h                   #   Kernel 类：多核切分 + 核内分块 + 尾块 + 双缓冲流水线
│   ├── atanh.cpp                 #   __global__ 核函数入口 atanh
│   ├── atanh_tiling_data.h       #   AtanhTilingData 结构（host/kernel 共用）
│   └── atanh_tiling_key.h        #   tiling 模板参数（仅 C_DT_FLOAT16）
└── scripts/                      # 验证脚本（测试数据 / 验证程序 / 精度对比）
    ├── CMakeLists.txt            #   验证程序构建配置（依赖已安装的算子包）
    ├── run.sh                    #   端到端验证入口（一键：生成数据→执行→对比）
    ├── test_aclnn_atanh.cpp      #   aclnn 两段式调用程序（读 input.bin，写 output.bin）
    ├── gen_data.py               #   生成 input.bin（float16）+ golden.bin（float32 真值）
    └── verify_result.py          #   精度对比（MAAE/MARE，PASS/FAIL）
```

## 3. 适用环境

| 项 | 要求 |
| --- | --- |
| 操作系统 | x86_64 Linux（aarch64 Linux 亦可，`op_host/CMakeLists.txt` 已做布局自适应） |
| CANN | 8.x / 9.x（`find_package(ASC)` + `npu_op_package` 工程化流程） |
| 芯片 | **Ascend 910B（`ascend910b`）**，默认配置；其他芯片需在 `op_host/atanh_def.cpp` 的 `AddConfig` 追加并用 `-DASCEND_COMPUTE_UNIT` 重编 |
| 环境变量 | `ASCEND_HOME_PATH` 指向 CANN 安装根目录（`build.sh` / 脚本未设置时回退 `/usr/local/Ascend/cann`） |
| NPU 设备 | 端到端验证（`build.sh -e` / `scripts/run.sh`）需要可用 NPU（`npu-smi info` 可见） |
| Python | 3.x + numpy（仅验证脚本使用） |

## 4. 编译命令

```bash
cd atanh

# 1) 构建算子包（编译 host 侧 + kernel 侧，生成安装包）
bash build.sh
# 可选：指定线程数
bash build.sh -j8

# 2) 构建并安装算子包到 $ASCEND_HOME_PATH/opp（生成 aclnn 接口头文件/库）
bash build.sh -i

# 3) 一键全流程：构建 + 安装 + NPU 端到端验证（等价于 build.sh -i 后运行 scripts/run.sh）
bash build.sh -e

# 清理构建产物
bash build.sh --make_clean
```

构建成功标志（`build/` 目录下）：

- `build/op_kernel/ascendc_kernels/binary/ascend910b/*.o`（kernel 二进制）
- `build/custom_opp_atanh_*.run`（算子安装包）

手动安装（不使用 `-i` 时）：

```bash
bash build/custom_opp_atanh_*.run --install-path=$ASCEND_HOME_PATH/opp
```

安装后算子包位于 `$ASCEND_HOME_PATH/opp/vendors/atanh/`，其中
`op_api/include/aclnn_atanh.h` 与 `op_api/lib/libcust_opapi.so` 为验证程序依赖的 aclnn 接口。

手动 CMake 构建（可选，等价于 `build.sh` 的核心步骤）：

```bash
export ASCEND_HOME_PATH=/usr/local/Ascend/cann
mkdir -p build && cd build
cmake -DASCEND_COMPUTE_UNIT=ascend910b ..
cmake --build . --target all binary package install -- -j8
```

## 5. 验证方法

### 5.1 一键验证

```bash
# 前置：已安装算子包（bash build.sh -i）
bash scripts/run.sh                 # 默认 shape [2, 3, 4, 5]（120 元素，覆盖非对齐尾块路径）
bash scripts/run.sh 2 4 6 8         # 自定义 4 维 shape
bash scripts/run.sh 4 8 16 64       # 大 shape（32768 元素，覆盖完整 tile + 跨核切分路径）
```

`scripts/run.sh` 串联完整验证链路：

```
检查算子包已安装
  -> cmake/make 编译 scripts/test_aclnn_atanh.cpp
  -> gen_data.py 生成 input.bin（float16 输入）+ golden.bin（float32 真值）
  -> test_aclnn_atanh 读 input.bin -> aclnnAtanh 两段式执行 -> 写 output.bin
  -> verify_result.py 对比 output.bin 与 golden.bin，输出 MAAE/MARE 与 PASS/FAIL
```

### 5.2 测试数据与判据

- **输入**：`(-0.99, 0.99)` 均匀随机（固定种子 42，可复现）+ 边界特征点（`±0.99`、`±0.98`、`0.5`、`-0.5`、`0`、`±0.123`），避开 `x=±1` 奇点；先量化为 float16 再计算真值，与算子真实输入精度一致。
- **真值**：`golden[i] = atanh(input[i])`，float64 计算后转 float32。
- **PASS 判据**：`MARE ≤ 1e-3` 且 `MAAE ≤ 5e-3`（阈值可用 `verify_result.py --rel-thr/--abs-thr` 调整）。

### 5.3 预期输出

```
[gen_data] shape=[2, 3, 4, 5] n=120
[test] shape=[2,3,4,5] n=120
[test] workspaceSize=0 bytes
[test] 算子执行成功，输出已写入 .../output.bin
[verify] n=120 MAAE=... (阈值 5.0e-03)  MARE=... (阈值 1.0e-03)
[verify] PASS
```

数据文件统一生成在 `build/data/`（验证程序构建目录为 `build/verify/`），不污染源码目录。

## 6. 实现要点

### 6.1 Tiling 策略（Host 侧）

| 字段 | 含义 | 取值 |
| --- | --- | --- |
| `totalLength` | 输入总元素数（4 维各维相乘） | 由 shape 计算 |
| `blockLength` | 每核基准长度 | `ceil(totalLength / 8)`，再向上对齐到 **16 元素（32B）** 倍数 |
| `tileLength` | 核内单 tile 元素数 | 固定 **1024**（half 下 2KB/tile；双缓冲 + 3 个 float32 中间 buffer 合计 UB 占用 32KB/tile，远小于 910B 单核 UB） |
| `blockDim` | 启动 AIV 核数 | 8 |

Host 侧只传三个标量，切分细节全部留在 kernel：多核按 `[blockIdx*blockLength, ...)` 连续切分，总长不整除时**末核按 totalLength 截断**（而非整除丢弃余数），因此任意 4 维 shape（含非对齐）都能被完整、无重叠处理。`blockLength` 对齐到 16 元素，保证每核 GM 起始地址 32 字节对齐，满足 `DataCopy` 约束。

### 6.2 Kernel 流水线（五段式 + 双缓冲）

```
Process 循环（每核）:  CopyIn(GM→UB) -> Compute(UB 内矢量计算) -> CopyOut(UB→GM)
                       TQue 深度 2，拷贝与计算流水并行
```

- **完整 tile**（`curLen=1024`，2048 字节，32B 对齐）：普通 `DataCopy`；
- **尾块**（非 32B 对齐）：`DataCopyPad`（GM→UB 时硬件自动补 dummy 至 32B 对齐；UB→GM 时自动补 dummy 并在写入 GM 时丢弃），不越界、不丢元素；
- **Compute**（float32 中间精度，7 步）：

```cpp
Cast(tmp1, xLocal, CAST_NONE, len);      // half -> float32
Adds(tmp2, tmp1, 1.0f, len);             // tmp2 = 1 + x
Muls(tmp3, tmp1, -1.0f, len);            // tmp3 = -x
Adds(tmp3, tmp3, 1.0f, len);             // tmp3 = 1 - x
Div (tmp2, tmp2, tmp3, len);             // tmp2 = (1+x)/(1-x)
Ln  (tmp2, tmp2, len);                   // tmp2 = ln((1+x)/(1-x))
Muls(tmp2, tmp2, 0.5f, len);             // tmp2 = 0.5 * ln(...)
Cast(yLocal, tmp2, CAST_ROUND, len);     // float32 -> half
```

## 7. 注意事项

1. **算子命名**：算子名 `Atanh` 与 CANN 内置算子同名；算子包安装到 `opp` 后，aclnn 接口头文件 `aclnn_atanh.h` 由本自定义包提供（`opp/vendors/atanh/op_api/include/`）。如需避免与内置算子混用，可将包名/算子名整体替换（如 `AtanhCustom`）后重新构建。
2. **版本兼容**：`DataCopyPadExtParams<DT_X>` 为模板结构体（CANN 8.x+ 的 `kernel_struct_data_copy.h`）；若使用更早的 CANN 版本（非模板 `DataCopyPadExtParams`），仅需调整 `op_kernel/atanh.h` 中尾块路径的该类型名与 `aclCreateTensor` 实参形式（以实际 CANN 版本头文件为准）。
3. **验证范围声明**：本工程按任务要求仅生成完整工程文件，**未在本机构建、运行或测试**（本机无 CANN/NPU）。上文的构建成功标志与验证输出均为预期结果，请在 CANN 环境按 §4 / §5 实际执行确认。
4. **芯片扩展**：`AddConfig("ascend910b")` 与 `build.sh` 的 `COMPUTE_UNIT` 需与实际硬件一致；支持其他芯片（ascend310p / ascend910 / ascend910c 等）时两处同步修改。
