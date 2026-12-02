# add_custom 算子工程（Ascend C）

## 1. 算子功能

`add_custom` 对两个形状相同的二维张量 `x`、`y` 执行逐元素加法，输出张量 `z`：

```text
z = x + y
z[i][j] = x[i][j] + y[i][j]
```

### 命名说明

CANN 中算子类型（OpType）与核函数名分开命名，本工程对应关系如下：

| 项目 | 名称 |
| --- | --- |
| 工程目录 / 核函数名 | `add_custom` |
| 算子类型（OpType） | `AddCustom` |
| 生成的 ACLNN 接口 | `aclnnAddCustom` |
| Host 实现 | `op_host/add_custom.cpp` |
| Kernel 实现 | `op_kernel/add_custom.cpp` |

### 规格

| 项目 | 说明 |
| --- | --- |
| 输入 `x` | 二维张量 `[N2, N1]`，`float16`，`ND` |
| 输入 `y` | 二维张量 `[N2, N1]`，`float16`，`ND` |
| 输出 `z` | 二维张量 `[N2, N1]`，`float16`，`ND` |
| Shape 约束 | `x`、`y` 均为 2 维且对应维度相等；不支持广播 |
| 计算方式 | 逐元素 `x + y`，按 `float16` 输出 |
| 数据格式 | ND（连续内存） |
| 其他输入输出 | 无属性，无可选输入 |
| Workspace | 0 字节 |

Host 侧会检查输入输出数据类型、二维形状以及 `x`/`y` 形状一致性；动态维度解析完成后，Tiling 阶段要求实际维度非负。

---

## 2. 适用环境

### 2.1 软件环境

- Linux（x86_64 或 aarch64），本工程不提供 Windows 下的 CANN 编译流程。
- CANN 8.3.RC1 及以上，需包含 Ascend C 的 ASC CMake 工程接口
  （`find_package(ASC)`、`npu_op_*`）和 `msopst` 工具。
- CMake 3.16 及以上，GNU Make，Bash。
- Python 3.8 及以上（仅 `scripts/` 下的数据生成、结果校验脚本使用，只依赖 Python 标准库）。
- 板上运行还需安装与 CANN 版本匹配的 NPU 驱动和固件。

### 2.2 硬件环境

本工程提供的 Host OpDef 配置和 `build.sh` 支持以下 compute unit：

| compute unit | 产品系列 |
| --- | --- |
| `ascend910b`（默认） | Atlas A2 训练系列 / Atlas A2 推理系列 |
| `ascend910_93` | Atlas A3 训练系列 / Atlas A3 推理系列 |
| `ascend310b` | Atlas 200I/500 A2 推理产品 |

Kernel 使用 `DataCopyPad` 处理非 32 字节对齐的尾块。该接口在 Atlas 训练系列、
Atlas 推理系列 AI Core/Vector Core（`ascend910`、`ascend310p`）上不可用，
因此本工程未将这两个 compute unit 加入 OpDef 和构建脚本。若要在上述产品上运行，
需要改用对齐切分加标量尾处理的实现，并将 `ascend910`/`ascend310p` 加入
`op_host/add_custom.cpp` 的 `AddConfig` 列表。

> 上述环境信息是工程适配范围，不代表本次交付已实际编译或上板验证。

---

## 3. 目录结构

工程根目录严格只包含以下六项：

```text
add_custom/
├── op_host/
│   ├── add_custom.cpp          # 算子原型、InferShape/InferDataType、Tiling
│   └── add_custom_tiling.h     # Host 侧 Tiling 常量，并引用共享 TilingData
├── op_kernel/
│   ├── add_custom.cpp          # add_custom 核函数与多核切分实现
│   └── add_custom_tiling.h     # Host/Kernel 共享的标准 C++ POD TilingData
├── scripts/
│   ├── gen_test_data.py        # 生成可复现的 float16 输入和 CPU 参考结果
│   ├── check_result.py         # 对实际输出与 CPU 参考结果做数值比对
│   ├── run_st_test.sh          # 使用官方 msOpST 生成并执行上板 ST
│   └── verify_project.py       # 交付目录、禁止文件和源码契约的静态检查
├── build.sh                    # 构建入口
├── CMakeLists.txt              # ASC/Ascend C 构建配置
└── README.md                   # 本文档
```

说明：

- 测试与验证脚本全部位于 `scripts/`，工程中不存在 `test/`、`tests/`。
- 根目录没有 `.gitignore`、`.gitkeep` 等 Git 元数据，也没有编译产物、日志、缓存或压缩包。
- TilingData 是 Host/Kernel 共用的 POD 结构。CANN 在线编译只会打包 `op_kernel/`
  下的源码和头文件，因此该结构放在 `op_kernel/add_custom_tiling.h`；
  `op_host/add_custom_tiling.h` 保存 Host 侧切分常量并引用该共享结构。

---

## 4. 实现说明

### 4.1 Host 侧

`op_host/add_custom.cpp` 完成以下工作：

1. 通过 `OpDef` 注册 `AddCustom`：
   - 输入：`x`、`y`，`float16`，`ND`；
   - 输出：`z`，`float16`，`ND`；
   - 注册 `InferShape`、`InferDataType` 和 `TilingFunc`。
2. `InferShape`：
   - 只接受 2 维 Shape；
   - 校验 `x` 与 `y` 的对应维度相等，输出 Shape 与输入一致。
3. `InferDataType`：
   - 只接受 `float16`，输出数据类型为 `float16`。
4. Tiling：
   - 根据 `N2 * N1` 计算总元素数；
   - 总元素数限制在 `uint32_t` 范围内；
   - 最多使用 8 个 Block，小 Shape 自动减少 Block 数；
   - Tile 元素数按 16（32 字节）对齐，最大 4096，并写入 TilingData；
   - Workspace 设置为 0。

### 4.2 Kernel 侧

`op_kernel/add_custom.cpp` 是核函数 `add_custom` 的实现：

- 按 `GetBlockIdx()` 将总数据切分为连续、16 元素对齐的核间分片，最后一个核
  处理剩余数据；
- 每个核在自己的分片内按 `tileLength` 循环，使用 2 级缓冲（`BUFFER_NUM = 2`）；
- `CopyIn` 使用 `DataCopyPad` 将 `x`、`y` 从 GM 搬入 UB。最后一个 Tile 长度
  不是 32 字节整数倍时，补齐区域填 0，不会越界访问 GM；
- `Compute` 调用 `AscendC::Add` 计算对齐后的 Tile，结果写入 VECOUT 队列；
- `CopyOut` 使用 `DataCopyPad` 只写回真实的元素字节数，不会覆盖输出张量之后的
  内存；
- 总元素数为 0 时直接返回，不发起数据搬运。

数据流：

```text
GM(x, y) --DataCopyPad--> UB(xLocal, yLocal) --AscendC::Add--> UB(zLocal)
         --DataCopyPad(valid bytes only)--> GM(z)
```

---

## 5. 编译命令

### 5.1 配置 CANN 环境

```bash
cd /path/to/add_custom
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
source "${ASCEND_HOME_PATH}/bin/setenv.bash"
```

若安装包使用新版路径，也可执行：

```bash
source "${ASCEND_HOME_PATH}/set_env.sh"
```

`build.sh` 也会尝试自动查找 CANN 并 source 环境脚本；显式配置更便于排查问题。

### 5.2 一键构建

```bash
bash build.sh --soc ascend910b --clean
```

常用参数：

```text
--soc <name>          ascend910b（默认）、ascend910_93、ascend310b
--cann-home <path>    指定 CANN 安装目录
--jobs, -j <n>        并行编译任务数，默认 nproc
--clean               配置前清理 build/ 目录
-h, --help            查看帮助
```

示例：

```bash
bash build.sh --soc ascend910_93 --clean -j 16
```

构建成功后在工程根目录的 `build/` 下生成：

```text
build/custom_opp_<target_os>_<target_architecture>.run
```

同时会生成 `build/autogen/aclnn_add_custom.h`、Tiling 库、算子原型库和 Kernel
二进制等中间产物。`build/` 是构建目录，不属于交付内容。

### 5.3 直接使用 CMake（可选）

```bash
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
source "${ASCEND_HOME_PATH}/bin/setenv.bash"
export CMAKE_PREFIX_PATH="${ASCEND_HOME_PATH}/compiler/tikcpp/ascendc_kernel_cmake:${CMAKE_PREFIX_PATH:-}"

cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="${PWD}/build" \
  -DASCEND_CANN_PACKAGE_PATH="${ASCEND_HOME_PATH}" \
  -DASCEND_COMPUTE_UNIT=ascend910b

cmake --build build --target binary package --parallel "$(nproc)"
```

---

## 6. 部署与调用

编译产物是自定义算子安装包，部署前确认已配置 `ASCEND_OPP_PATH`：

```bash
cd build
./custom_opp_*.run --quiet
```

安装后，算子 API 头文件和动态库位于 `$ASCEND_OPP_PATH/vendors/customize/`
目录下。调用流程为：

```text
aclnnAddCustomGetWorkspaceSize(x, y, z, &workspaceSize, &executor)
aclnnAddCustom(workspace, workspaceSize, executor, stream)
```

生成的接口声明位于 `build/autogen/aclnn_add_custom.h`，可直接用于 ACLNN 单算子
调用程序。由于本算子 Workspace 为 0，`workspaceSize` 预期为 0，仍应按 ACLNN
标准流程创建并传入执行器。

---

## 7. 验证方法

本次交付只生成工程文件，未编译、未上板、未执行测试。可按下述顺序验证。

### 7.1 交付目录静态自检（无需 CANN）

```bash
python3 scripts/verify_project.py
```

检查内容：

- 根目录是否恰好为要求的六项；
- 必需文件是否齐全；
- 是否存在 `.git*`、`__pycache__`、`build/`、`.o`、`.so`、`.log`、`.zip`
  等禁止文件；
- Host/Kernel/CMake 是否保留关键声明（`OP_ADD(AddCustom)`、`AscendC::Add`、
  `REGISTER_TILING_DEFAULT` 等）。

> 该检查是严格的交付检查。执行编译或 ST 后工程根目录会出现 `build/`，
> 此时应先清理生成目录或只在交付前运行该脚本。

### 7.2 生成 CPU 参考数据并做数值比对

生成固定随机种子的 2 维 `float16` 输入、期望输出和元数据：

```bash
python3 scripts/gen_test_data.py --shape 8 2048 --seed 2026
```

默认输出到 `build/test_data/`：

```text
x.bin            # float16 小端输入
y.bin            # float16 小端输入
z_expected.bin   # CPU 参考结果（float16）
meta.json        # shape、种子、容差等
```

将算子在板上产生的输出保存为 `build/test_data/z_actual.bin` 后：

```bash
python3 scripts/check_result.py \
  --actual build/test_data/z_actual.bin \
  --expected build/test_data/z_expected.bin \
  --atol 1e-3 --rtol 1e-3
```

脚本输出比较元素数、最大绝对误差和不匹配数量；全部满足容差时返回 0 并打印
`PASS`，否则返回非 0 并打印前若干个失配位置。该步骤验证的是数据与结果，
不会自行调用 NPU。

### 7.3 官方 msOpST 上板测试

确保 CANN 工具链和 NPU 可用，并已完成算子编译/部署，然后执行：

```bash
bash scripts/run_st_test.sh --soc Ascend910B1
```

`run_st_test.sh` 做了三件事：

1. 从 `op_host/add_custom.cpp` 自动生成 ST 用例；
2. 调用 `msopst run` 在指定芯片上编译、执行测试；
3. 将全部 ST 工程和输出保存在 `build/st/` 下。

`--soc` 使用 `npu-smi info` 中的芯片名加 `Ascend` 前缀，例如
`Ascend910B1`、`Ascend910B2`、`Ascend310B1`；它和构建阶段的 compute unit
（小写 `ascend910b` 等）不是同一个参数。

### 7.4 建议的验收标准

1. `verify_project.py` 通过；
2. `build.sh` 成功生成 `custom_opp_*.run`；
3. msOpST 用 2 维 `float16` 正常 Shape 和至少一个非 16 对齐 Shape
   （例如 `[3, 1001]`）执行通过；
4. 若自行采集输出，`check_result.py` 在 `atol=rtol=1e-3` 下通过。

---

## 8. 约束与注意事项

- 仅支持 2 维、形状相同的 `x`/`y`，不支持广播、属性、非连续布局和多输出。
- 仅支持 `float16` 与 `ND`；其他 dtype/format 会在 Host 校验或框架校验阶段失败。
- 总元素数不得超过 `UINT32_MAX`；实际硬件可处理范围还受单次运行资源限制。
- Host 的 Shape 推导允许相同的动态维（`-1`），但 Tiling 执行时维度必须已解析
  为非负值。
- 当尾块长度不是 16 元素整数倍时，Kernel 会在 UB 中补 0 参与向量计算，但只
  把有效字节写回 GM，因此不会修改输出范围之外的数据。
- 新增其他 compute unit 前，必须确认其 `DataCopyPad` 支持情况，或替换尾块
  搬运策略。
- 不要把 `build/`、测试数据、日志或 `.run` 安装包放回交付目录。

---

## 9. 构建产物与交付边界

交付目录只包含源码、构建入口、构建配置和上述脚本；以下内容应仅存在于运行时：

- `build/`（CMake 缓存、autogen、目标文件、安装包等）
- `build/st/`（msOpST 生成文件）
- `build/test_data/`（测试输入和结果）
- 任何 `.run`、`.o`、`.so`、`.log`、`.bin` 文件

如需重新提交工程，请删除这些运行时目录后执行
`python3 scripts/verify_project.py` 确认目录干净。
