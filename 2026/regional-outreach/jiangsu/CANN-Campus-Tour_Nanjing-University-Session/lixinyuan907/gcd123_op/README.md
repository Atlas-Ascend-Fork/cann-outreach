# gcd123 —— 基于 AscendC 的最大公约数算子

## 1. 算子功能

`gcd123` 是一个逐元素求最大公约数（Greatest Common Divisor）的自定义算子：

- 输入 `self`、`other` 两个张量，输出 `out` 一个张量；
- 三个张量均为 4 维，Shape 形如 `[N4, N3, N2, N1]`；
- `self` 与 `other` 的 Shape 满足 Broadcast 关系，`out` 的 Shape 等于两者广播之后的 Shape；
- 数据类型 `float16`，数据格式 `ND`。

计算表达式（`i` 为广播后输出空间的任意下标）：

```
out[i] = gcd( self[i 映射到 self 的下标], other[i 映射到 other 的下标] )
```

其中 `gcd` 采用欧几里得（辗转相除）算法，并约定 `gcd(a, 0) = a`、`gcd(0, 0) = 0`。

## 2. 算子规格

| 项目 | 取值 |
| --- | --- |
| 算子名称 | `gcd123` |
| 算子原型（OpType） | `Gcd123` |
| Kernel 入口函数 | `gcd123` |
| 输入参数 | `self`、`other`（均为必选） |
| 输出参数 | `out`（必选） |
| 数据类型 | `float16`（两个输入与输出一致） |
| 数据格式 | `ND` |
| Shape 维度 | 4 维，`[N4, N3, N2, N1]` |
| Shape 关系 | `out.shape = broadcast(self.shape, other.shape)` |
| 广播规则 | NumPy / ONNX 规则：右对齐后逐维比较，每维须满足两者相等或其中之一为 1 |
| 目标 SoC | `ascend910b`、`ascend910_93` |

Broadcast 示例：

| self Shape | other Shape | out Shape |
| --- | --- | --- |
| `[2, 3, 4, 5]` | `[2, 3, 4, 5]` | `[2, 3, 4, 5]` |
| `[2, 3, 4, 5]` | `[2, 3, 4, 1]` | `[2, 3, 4, 5]` |
| `[2, 3, 4, 5]` | `[2, 1, 4, 1]` | `[2, 3, 4, 5]` |
| `[1, 3, 1, 5]` | `[2, 3, 4, 5]` | `[2, 3, 4, 5]` |
| `[1, 1, 1, 1]` | `[2, 3, 4, 5]` | `[2, 3, 4, 5]` |
| `[2, 1, 1, 5]` | `[1, 3, 4, 1]` | `[2, 3, 4, 5]` |

## 3. 实现说明

### 3.1 总体结构

```
Host 侧（op_host/）                          Kernel 侧（op_kernel/）
  算子原型注册 self/other -> out               按核切分输出元素区间
  InferShape / InferDataType（广播推导）   →   读 GM -> 标量求 gcd -> 写 GM
  Tiling（广播步长 + 切分信息）                （用 Tiling 下发的步长还原广播下标）
                                   TilingData
```

### 3.2 Host 侧 `op_host/`

| 文件 | 职责 |
| --- | --- |
| `gcd123.cpp` | 算子原型注册（`Input("self")` / `Input("other")` / `Output("out")`，`float16` + `ND`）、`InferShape4Gcd123`（广播推导输出 Shape）、`InferDataType4Gcd123`（输出类型与输入一致）、`TilingForGcd123`（填充 TilingData） |
| `gcd123_tiling.h` | `Gcd123TilingData` 结构定义，并用 `REGISTER_TILING_DATA_CLASS(Gcd123, Gcd123TilingData)` 与算子类型绑定 |

Tiling 的关键处理：

1. 把 `self` / `other` / `out` 的 Shape 右对齐补齐成 4 维（不足 4 维时高位补 1）；
2. 校验广播合法性（某一维输入要么等于输出该维，要么为 1），不满足直接返回失败；
3. 计算两个输入的**广播步长**：按行主序算出自然步长后，把「输入为 1、输出大于 1」的维度步长置 0。
   这样 Kernel 侧只用一条加权和就能定位广播元素：

   ```
   offset = i0 * stride0 + i1 * stride1 + i2 * stride2 + i3 * stride3
   ```

4. 按 AIV 核数切分：元素很少时按「每核至少 64 个元素」缩减核数，避免空核调度开销；
5. 记录 `totalLength`、`usedBlockNum`、两个输入元素总数以及是否需要广播，写入 TilingData。

### 3.3 Kernel 侧 `op_kernel/`

| 文件 | 职责 |
| --- | --- |
| `gcd123.cpp` | 核函数 `gcd123`：AIV-only 调度，按 Tiling 切分区间，逐元素求 gcd 后写回 |

实现要点：

- **AIV-only**：`KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)`，本算子只用标量计算单元，避免同一份计算在 AIC / AIV 上重复执行；
- **两条路径**：
  - 快路径：两个输入都与 `out` 同 Shape 时，线性下标即源下标，直接顺序遍历；
  - 通用路径：把 `out` 的线性下标拆成 4 维坐标，再按 Tiling 下发的步长加权求和定位两个输入的源元素；
- **为什么用标量实现**：AscendC 没有求最大公约数的向量指令，GCD 本质是逐元素整数运算，
  标量单元实现语义最直接；向量化（如向量化二分 GCD）属于后续性能优化项，不影响功能正确性。

### 3.4 数值语义（float16 与整数）

AscendC 的 GCD 建立在整数之上，而本题数据类型是 `float16`，因此约定：

1. 输入元素按**四舍五入取整**后参与计算；
2. **负数取绝对值**参与计算（`gcd(-6, 4) = gcd(6, 4) = 2`）；
3. 结果转回 `float16` 输出。

由于 `float16` 只能精确表示 `|x| <= 2048` 的整数，输入应保持在该范围内，否则取整阶段就会丢精度。

## 4. 适用环境

| 项目 | 要求 |
| --- | --- |
| 操作系统 | Linux x86_64 / aarch64（CANN Toolkit 不支持 Windows，Windows 下仅可阅读工程） |
| 硬件 | Atlas 训练/推理产品（Ascend 910B 系列，SoC 版本 `ascend910b` / `ascend910_93`） |
| CANN | Ascend CANN Toolkit ≥ 7.0（建议 8.0 及以上），需包含 Ascend C 编译器与 GE |
| 构建工具 | CMake ≥ 3.16、gcc/g++ ≥ 7.3、bash |
| 验证脚本 | Python 3.7+、NumPy |
| 环境变量 | 已 `source ${ASCEND_HOME_PATH}/bin/setenv.bash`（构建时必须有 `ASCEND_HOME_PATH`） |

检查环境是否就绪：

```bash
echo ${ASCEND_HOME_PATH}
npu-smi info
cmake --version
python3 -c "import numpy; print(numpy.__version__)"
```

## 5. 目录结构

```
gcd123_op/
├── CMakeLists.txt          构建配置：Host 侧原型/Tiling 动态库 + Kernel 侧 AscendC 目标库
├── build.sh                构建入口：环境检查、参数解析、cmake 配置与编译
├── README.md               本文件
├── op_host/
│   ├── gcd123.cpp          Host 侧实现：原型注册、InferShape/InferDataType、Tiling
│   └── gcd123_tiling.h     TilingData 结构定义（Host 与 Kernel 共用）
├── op_kernel/
│   └── gcd123.cpp          Kernel 侧实现：广播下标还原 + 标量 gcd
└── scripts/
    ├── gen_test_data.py    生成 float16 输入、golden 输出、单算子模型描述
    ├── compare_result.py   设备侧输出与 golden 比对
    └── verify.sh           统一验证入口（生成数据 + 批量比对）
```

## 6. 编译命令

```bash
# 1. 加载 CANN 环境（路径按实际安装位置调整）
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 2. 进入工程目录
cd gcd123_op

# 3. 构建（默认 ascend910b）
./build.sh
```

常用选项：

```bash
./build.sh --soc=ascend910_93   # 指定目标 SoC
./build.sh -j 8                 # 指定并行编译任务数
./build.sh -c                   # 仅清理 build/ 与 build_out/
./build.sh -h                   # 查看帮助
```

产物说明：

| 路径 | 说明 |
| --- | --- |
| `build_out/libgcd123_op_host.so` | Host 侧动态库：算子原型、InferShape、InferDataType、Tiling 注册 |
| `build/` | CMake 中间产物，含 Kernel 侧目标库 `gcd123_kernel` |
| `build_out/test_data/` | 运行验证脚本后生成的测试数据（构建本身不产生） |

本工程只做「编译」，不包含算子包打包与安装步骤。若要走完整的自定义算子包流程，
需要把这里的 `op_host/`（原型与 Tiling）与 `op_kernel/`（Kernel 实现）接入 CANN 的
自定义算子工程（`msopgen` 生成的工程结构）后打包安装，安装后才可由 `atc` 或 `aclnn` 接口调用。

## 7. 验证方法

验证分两步：**离线生成数据**（无需设备）与 **上板执行比对**（需要 Ascend 设备）。

### 7.1 生成验证数据（无需设备）

```bash
cd gcd123_op
python3 scripts/gen_test_data.py
```

脚本在 `build_out/test_data/` 下按用例生成：

```
build_out/test_data/
├── manifest.json                     全部用例汇总
├── case_01_same_shape/
│   ├── self.bin                      float16 输入 1
│   ├── other.bin                     float16 输入 2
│   ├── golden.bin                    float16 期望输出
│   ├── singleop.json                 atc 单算子模型描述
│   └── case_info.json                用例元信息（Shape / 文件清单）
└── case_02_bcast_last_dim/ ...
```

用例覆盖：同 Shape、末维广播、尾部两维广播、self 广播、标量广播、混合广播、
含 0 的边界场景（`gcd(0, n)`、`gcd(0, 0)`）、以及 float16 整数上限 2048 的边界。
脚本还会自检 golden 的正确性（golden 必须整除两个输入），自检不通过会直接报错退出。

常用参数：

```bash
python3 scripts/gen_test_data.py --output-dir /tmp/gcd123_data   # 指定输出目录
python3 scripts/gen_test_data.py --seed 7                        # 更换随机种子
python3 scripts/gen_test_data.py --clean                         # 先清空输出目录
```

### 7.2 上板执行（需要 Ascend 设备）

算子安装到 OPP 自定义算子目录后，用单算子模型方式执行（以 `case_01_same_shape` 为例）：

```bash
# 1) 用单算子 json 编译出 .om
atc --singleop=build_out/test_data/case_01_same_shape/singleop.json \
    --output=build_out/test_data/case_01_same_shape/model \
    --soc_version=Ascend910B1

# 2) 用 msame 或自备 ACL 程序，按 self.bin / other.bin 顺序喂入两个输入
msame --model build_out/test_data/case_01_same_shape/model/*.om \
      --input build_out/test_data/case_01_same_shape/self.bin,build_out/test_data/case_01_same_shape/other.bin \
      --output build_out/test_data/case_01_same_shape/device
```

把输出整理成约定的目录结构（每个用例一个子目录，文件名为 `out.bin`）：

```
build_out/device_out/
├── case_01_same_shape/out.bin
├── case_02_bcast_last_dim/out.bin
└── ...
```

> 注：`atc` / `msame` 属于 CANN 自带工具，需按实际安装路径加入 `PATH`；
> 若环境中没有 `msame`，可用任意 ACL 推理样例程序代替，只要最终按上述结构落盘即可。

### 7.3 结果比对

```bash
cd gcd123_op
./scripts/verify.sh --actual-dir build_out/device_out
```

`verify.sh` 会先生成（或复用）验证数据，再逐用例调用 `compare_result.py` 比对，
最后输出「用例总数 / 通过 / 失败 / 跳过」汇总，有失败时返回非 0 退出码。
GCD 结果是整数，`float16` 可精确表示，因此默认**逐元素严格相等**（`--atol 0`）。

只比对单个用例时可直接调用比对脚本：

```bash
python3 scripts/compare_result.py \
    --case-dir build_out/test_data/case_01_same_shape \
    --actual  build_out/device_out/case_01_same_shape/out.bin
```

## 8. 精度与限制

1. **整数语义**：输入须为整数值；`float16` 只能精确表示 `|x| <= 2048` 的整数，
   超出该范围时取整会引入误差，属于本算子的适用边界。
2. **负数**：按绝对值参与计算。
3. **非整数输入**：按四舍五入取整后计算，不报错。
4. **维度**：仅支持不超过 4 维的输入，广播规则为 NumPy / ONNX 风格（无 stride 广播、无插入新维）。
5. **数据类型**：只注册了 `float16`；如需 `float32` / `int32`，需在 `op_host/gcd123.cpp`
   的原型 `DataType` 列表中扩展，并在 Kernel 侧补充对应的取整分支。
6. **性能**：当前为标量逐元素实现，功能正确但不追求吞吐；数据量大时瓶颈在 GM 标量读写，
   后续可考虑按「同 Shape 快路径 + UB 批量搬运」或向量化二分 GCD 优化。
7. **SoC 支持**：原型 `AddConfig` 只注册了 `ascend910b` / `ascend910_93`，
   Kernel 使用了 AIV-only 调度；若移植到其它 SoC，需确认该调度方式的支持情况。

## 9. 常见问题

| 现象 | 原因与处理 |
| --- | --- |
| `未检测到 ASCEND_HOME_PATH` | 未 source CANN 环境脚本，执行 `source /usr/local/Ascend/ascend-toolkit/set_env.sh` |
| `未找到 AscendC 编译框架` | CANN Toolkit 安装不完整或版本过低（缺 Ascend C 编译组件），建议升级到 8.0+ |
| `不支持的 SoC` | `--soc` 只接受 `ascend910b` / `ascend910_93`，与原型 `AddConfig` 保持一致 |
| `atc` 报找不到算子 `Gcd123` | 算子原型库尚未安装到 OPP 自定义算子目录，需先完成算子包安装 |
| 比对出现大量不一致 | 先确认喂入顺序是 `self`、`other`，再确认输入数据未被其它脚本改写 |
