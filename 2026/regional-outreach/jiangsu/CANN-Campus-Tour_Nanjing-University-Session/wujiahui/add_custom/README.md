# add_custom 自定义算子（Ascend C）

对两个输入张量 `x, y` 执行**逐元素加法**，返回 `z`：

- **算子名**：`add_custom`（OpType：`AddCustom`）
- **数学公式**：`z = x + y`
- **shape**：2 维 `[N2, N1]`（如 `[1024, 1024]`）
- **数据类型**：`float16`（`half`）
- **数据格式**：`ND`
- **框架**：昇腾 CANN **Ascend C**（向量编程）

> ⚠️ **构建/运行环境**：本算子的编译与运行依赖 CANN 工具链 + 昇腾 NPU，必须在
> **Linux + 昇腾 NPU** 服务器上完成。当前工程文件是在 Windows 工作区生成的，
> 请先同步到 Linux 开发机再执行下文编译命令（Windows 上无法编译/运行）。

---

## 一、目录结构

```
AddCustom/
├── README.md                     # 本文件
├── add_custom.json               # msopgen 算子原型（用于生成工程脚手架）
├── cmake/
│   └── config.cmake              # 编译配置（需改 CANN 路径与目标芯片）
├── op_host/                      # host 侧
│   ├── add_custom_tiling.h       #   Tiling 数据结构（BEGIN_TILING_DATA_DEF）
│   └── add_custom.cpp            #   算子原型注册(参考) + TilingFunc(核心)
├── op_kernel/                    # kernel 侧
│   └── add_custom.cpp            #   Ascend C 核函数（多核切分 + 分块 + 矢量加法）
└── scripts/
    └── test_add_custom.py        # NPU 精度验证脚本（numpy golden 对比）
```

> 用 `msopgen` 生成工程后，还会自动补齐 **`build.sh`**、**`cmake/util/`**、
> 顶层 **`CMakeLists.txt`** 及各子目录的 CMakeLists —— 这些是 CANN 版本相关的构建
> 脚本，无需手改。下面"编译步骤"已包含这一自动生成过程。

---

## 二、环境准备（Linux 昇腾服务器）

```bash
# 1) 安装驱动、固件、CANN 软件包后，加载环境变量
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
# 或（若用 Ascend 安装脚本安装的默认路径）
source ${ASCEND_HOME_PATH}/set_env.sh

# 2) 查询目标 AI 处理器型号（用于替换 <soc_version>）
npu-smi info
#   例：Chip Name 为 910B  →  下文用 ascend910b
#   例：Chip Name 为 310P3 →  下文用 ascend310p3
```

---

## 三、编译（完整命令）

设目标芯片变量（按 `npu-smi info` 结果替换，例如 `ascend910b`）：

```bash
export SOC=ascend910b
```

### 步骤 1：用 msopgen 生成工程脚手架

```bash
# 假设本目录已同步到 Linux，例如位于 ~/work/add_custom_src/
cd ~/work/add_custom_src

# -i : 算子原型 JSON（本工程的 add_custom.json）
# -c : ai_core-<soc_version>，表示在 AI Core 上执行
# -lan cpp : 基于 Ascend C（C/C++）开发
# -out : 生成的工程目录
# -f aclnn : 生成"简易自定义算子工程"，产物为可直接调用的 aclnn 库
python -m msopgen gen -i add_custom.json -c ai_core-${SOC} -lan cpp \
        -out AddCustom -f aclnn
#  若 msopgen 不在 PATH，可用完整路径：
# ${ASCEND_HOME_PATH}/python/site-packages/bin/msopgen gen -i add_custom.json \
#         -c ai_core-${SOC} -lan cpp -out AddCustom -f aclnn
```

### 步骤 2：用本工程的源码覆盖生成的模板文件

msopgen 会生成同名模板文件，用本工程的实现覆盖它们：

```bash
cp op_host/add_custom_tiling.h  AddCustom/op_host/add_custom_tiling.h
cp op_host/add_custom.cpp       AddCustom/op_host/add_custom.cpp
cp op_kernel/add_custom.cpp     AddCustom/op_kernel/add_custom.cpp
cp cmake/config.cmake           AddCustom/cmake/config.cmake
```

> 说明：host 侧的"算子原型注册"部分（`REGISTER_OP`）属于脚手架，各 CANN 版本
> `msopgen` 生成的形式可能略有差异（如 `OpDef/OP_ADD` 风格）。若你的版本生成的
> 注册代码更完整，可**保留生成的注册代码**，仅把本工程里的 `TilingFunc` 合入即可；
> 核心算子逻辑是 `TilingFunc`（host）+ `add_custom.cpp`（kernel）+ `add_custom_tiling.h`。

### 步骤 3：修改编译配置

编辑 `AddCustom/cmake/config.cmake`，至少改两项：

| 参数 | 改成 | 说明 |
| --- | --- | --- |
| `ASCEND_CANN_PACKAGE_PATH` | 你的 CANN toolkit 路径 | 如 `/usr/local/Ascend/ascend-toolkit/latest` |
| `ASCEND_COMPUTE_UNIT` | `${SOC}` | 如 `ascend910b`，与 msopgen 的 `-c` 保持一致 |

### 步骤 4：执行编译

```bash
cd AddCustom
./build.sh
```

编译成功后，产物在 `AddCustom/build_out/op_api/` 下：

```
build_out/op_api/
├── include/aclnn_add_custom.h   # aclnn 头文件（含两阶段接口签名）
└── lib/libcust_opapi.so         # aclnn 动态库（可直接调用 add_custom）
```

> 若 `./build.sh` 报错，常见原因：`config.cmake` 里 CANN 路径/芯片型号填错、
> `msopgen` 的 `-c` 芯片型号与实际不符、或 CANN 未 `source set_env.sh`。

---

## 四、运行精度测试

```bash
cd AddCustom
python scripts/test_add_custom.py
# 自定义 shape / 随机种子：
python scripts/test_add_custom.py --shape 1024,1024 --seed 42
python scripts/test_add_custom.py --shape 7,5    # 非对齐 shape（验证尾数处理）
```

脚本会：生成 float16 的 `x, y` → CPU 用 numpy 算出 golden `z` → NPU 上跑
`aclnnAddCustom` → 对比误差。`PASS ✅` 表示精度通过。

> 注意：脚本通过 ctypes 调用 `libcust_opapi.so`，`aclnnAddCustom` 的确切形参以
> 生成的 `aclnn_add_custom.h` 为准，若形参不同请按头文件调整脚本里 `ADAPT` 标注处。

---

## 五、关键实现说明

### 1. Tiling（host → kernel 的切分参数）

`op_host/add_custom_tiling.h` 定义 Tiling 结构，只放 kernel 真正需要的字段：

| 字段 | 含义 |
| --- | --- |
| `totalLength` | 输入 `x` 的总元素数（2D `[N2,N1]` → `N2*N1`） |

核数切分**不放进结构**，而是 `TilingFunc` 里 `context->SetBlockDim(coreNum)` 设置，
kernel 侧用 `GetBlockNum()`（核数）、`GetBlockIdx()`（当前核编号）读取 —— 这是
Ascend C 多核切分的标准做法。`TilingFunc` 通过命名约定 `optiling::TilingFunc` 被框架自动挂接。

### 2. kernel 数据流（`op_kernel/add_custom.cpp`）

```
对每个 AICore（blockIdx = 0..coreNum-1）:
  本核负责连续段 [coreStart, coreStart+coreLen)      ← 最后一核处理尾数
  以 TILE(=512, 16 的倍数) 分块:
     1) DataCopy  : GM -> UB   (x, y)
     2) 计算      : 主体(16 对齐) 用 AscendC::Add 矢量加法；不足 16 的尾数用标量循环
     3) DataCopy  : UB -> GM   (z)
```

要点：
- **任意 shape 都正确**：`perCore = ceil(total/coreNum)`，最后一核只算 `totalStart` 之后的剩余；
  尾核不足一个核时直接 `return`。
- **矢量 + 标量兜底**：`Add` 要求长度为 16 的整数倍（half 向量宽度 16），主体走矢量，
  尾数（<16）走标量循环，兼顾性能与正确性。
- **TILE 可调**：`static constexpr uint32_t TILE = 512;` 可按 UB 大小/性能调整（保持 16 的倍数）。

---

## 六、注意事项

1. **注册代码版本相关**：`op_host/add_custom.cpp` 里 `REGISTER_OP` 段是参考实现，
   正式工程请以你 CANN 版本 `msopgen` 生成的注册代码为准（核心是 `TilingFunc`）。
2. **aclnn 接口版本相关**：测试脚本里 ctypes 的形参以生成的 `aclnn_add_custom.h` 为准。
3. **芯片型号一致性**：`msopgen -c`、`config.cmake 的 ASCEND_COMPUTE_UNIT`、
   `op_host/add_custom.cpp 的 AddConfig`（若保留）三处芯片型号需一致。
4. **本环境无法编译验证**：当前为 Windows 工作区，无 CANN/NPU，故未在此编译/运行，
   请在上文 Linux 环境执行。代码严格遵循 CANN 8.0 官方 Ascend C 模板的 API 与结构。
