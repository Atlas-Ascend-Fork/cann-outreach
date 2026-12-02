# add_custom 自定义算子工程

基于 **Ascend C（昇腾 CANN）** 开发的自定义算子工程。算子 `add_custom` 对两个输入张量 `x`、`y` 执行**逐元素加法**，输出结果张量 `z`，数学定义：

```
z = x + y
```

工程采用 CANN 自定义算子（aclnn 工程化）开发方式：Host 侧完成算子原型注册与 Tiling 计算，Kernel 侧使用 Ascend C 语言完成数据搬运与 Vector 计算，二者通过共享的 Tiling 数据结构传递调度信息。

---

## 1. 算子功能

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom`（算子类型 `AddCustom`，Kernel 入口函数 `add_custom`） |
| 数学定义 | `z = x + y`（逐元素加法，Elementwise Add） |
| 输入 | `x`、`y`，均为 2 维张量，shape 形如 `[N2, N1]`，两者 shape 一致 |
| 输出 | `z`，2 维张量，shape 与 `x` 相同 |
| 数据类型 | `float16` |
| 数据格式 | `ND` |
| workspace | 不需要（大小为 0） |

### 1.1 数据流（Kernel 侧）

每个 AI 核按 Tiling 划分处理自己负责的数据区间，采用**双缓冲（BUFFER_NUM = 2）流水线**：

```
GM ──MTE2──> UB ──Vector(Add)──> UB ──MTE3──> GM
        └──────────────── 双缓冲交替，搬运与计算重叠 ────────────────┘
```

### 1.2 Tiling 切分参数与 Shape 约束

Host 侧 Tiling 与 Kernel 侧按以下固定参数配套：

| 参数 | 取值 | 位置 |
| --- | --- | --- |
| `NUM_BLOCKS` | 8 | `op_host/add_custom.cpp` |
| `TILE_NUM` | 8 | `op_host/add_custom.cpp` |
| `BUFFER_NUM` | 2 | `op_kernel/add_custom.cpp` |
| `STATIC_TILE_LENGTH` | 128（元素） | `op_kernel/add_custom.cpp` |

Kernel 入口断言要求运行时分块长度等于编译期常量，即：

```
totalLength / NUM_BLOCKS / TILE_NUM / BUFFER_NUM == STATIC_TILE_LENGTH
```

因此默认参数下要求 **总元素数 `totalLength = 8 × 8 × 2 × 128 = 16384`**。
2 维 shape `[N2, N1]` 只需满足 `N2 × N1 = 16384`，例如 `[2, 8192]`、`[4, 4096]`、`[8, 2048]`、`[16, 1024]`、`[32, 512]`、`[64, 256]` 均可。
如需支持其它数据规模，请同步修改上述四个常量并保持配套关系。

---

## 2. 适用环境

| 项目 | 要求 |
| --- | --- |
| 操作系统 | Linux（如 openEuler / Ubuntu，昇腾 CANN 支持环境） |
| CANN | 已安装 CANN 软件包（支持 `find_package(ASC)` 与 `npu_op_*` CMake 接口的版本） |
| 硬件 | 昇腾 AI 处理器（默认构建目标 `ascend910b`，Atlas A2 系列） |
| Python | Python 3.x + `numpy`（功能验证脚本需要） |
| 工具 | CMake ≥ 3.19、GCC（CANN 编译器工具链由 CANN 自带） |

> 说明：`ASCEND_SOC_SERIES` 默认值为 `ascend910b`。若目标硬件不同（如 `ascend310b`），需**同时**修改
> `CMakeLists.txt` 中的 `ASCEND_SOC_SERIES` 与 `op_host/add_custom.cpp` 中 `AddConfig(...)` 的取值，保持二者一致。

---

## 3. 工程目录结构

```
add_custom/
├── CMakeLists.txt              # 工程根构建配置：声明算子包，挂接 op_host / op_kernel
├── README.md                   # 本说明文档
├── build.sh                    # 构建入口脚本
├── op_host/                    # Host 侧实现
│   ├── CMakeLists.txt          #   生成 aclnn 调用代码、编译 Host 侧 Tiling 库与接口库
│   └── add_custom.cpp          #   算子原型注册（OpDef + OP_ADD）、InferShape/InferDataType、Tiling 函数
├── op_kernel/                  # Kernel 侧实现（Ascend C）
│   ├── CMakeLists.txt          #   核函数源码声明与编译配置
│   ├── add_custom.cpp          #   核函数入口 + KernelAdd 双缓冲流水实现
│   └── add_custom_tiling.h     #   Tiling 数据结构 AddCustomTilingData（Host/Kernel 共享）
└── scripts/                    # 辅助脚本与验证脚本
    ├── check_env.sh            #   运行环境检查（CANN 环境变量、NPU 设备）
    ├── run_test.py             #   功能验证：ctypes 调用 aclnnAddCustom，比对 z 与 x+y
    └── build_and_run.sh        #   一键构建 + 验证
```

---

## 4. 编译命令

### 4.1 准备环境

```bash
# 加载 CANN 环境变量（按实际安装路径调整）
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

### 4.2 构建算子

```bash
cd add_custom
./build.sh              # 默认目标 ascend910b
# 或指定目标系列：
./build.sh ascend310b
```

`build.sh` 等价于：

```bash
mkdir -p build && cd build
cmake -DASCEND_SOC_SERIES=ascend910b ..
make -j$(nproc)
```

构建成功后，算子包（`cust_optiling` Tiling 库、`cust_opapi` aclnn 接口库、`ascendc_kernels` 核函数库）输出到 `build/` 目录下。

---

## 5. 验证方法

### 5.1 环境检查

```bash
bash scripts/check_env.sh
```

检查 `ASCEND_HOME` 等 CANN 环境变量、`set_env.sh`、`npu-smi` NPU 设备与 Python 环境。

### 5.2 功能验证（z = x + y 比对）

```bash
python3 scripts/run_test.py                 # 默认 shape [2, 8192]
python3 scripts/run_test.py --shape 4,4096  # 其它满足 N2*N1=16384 的 2 维 shape
python3 scripts/run_test.py --device 1      # 指定 NPU 设备号
```

验证脚本流程：
1. 递归查找 `build/` 下生成的 `libcust_opapi.so` 并加载（自动探测 `aclnnAddCustom` / `aclnn_add_custom` 两种接口命名）；
2. 初始化 ACL，在 NPU 上分配 `x`、`y`、`z`、workspace 内存，将随机 float16 输入 H2D 拷贝；
3. 先调用 `aclnnAddCustomGetWorkspaceSize` 查询 workspace，再调用 `aclnnAddCustom` 执行算子；
4. D2H 回读 `z`，与 Host 侧 numpy 参考结果 `x + y` 逐元素比对，最大绝对误差 ≤ 1e-2 判定 **PASS**。

### 5.3 一键构建 + 验证

```bash
bash scripts/build_and_run.sh
```

---

## 6. 关键实现说明

| 文件 | 关键内容 |
| --- | --- |
| `op_host/add_custom.cpp` | `namespace optiling`：`TilingFunc` 计算 `totalLength`/`tileNum` 并写入 `AddCustomTilingData`，设置核数 `SetSimdNumBlocks(8)`；`namespace ge`：`InferShape`（输出 shape = 输入 shape）、`InferDataType`（输出 dtype = 输入 dtype）；`namespace ops`：`AddCustom : OpDef` 声明 x/y/z 均为 `DT_FLOAT16` + `FORMAT_ND`，绑定 Tiling 与 `AddConfig("ascend910b")`，最后 `OP_ADD(AddCustom)` 注册算子原型 |
| `op_kernel/add_custom.cpp` | 入口 `extern "C" __global__ __aicore__ void add_custom(x, y, z, workspace, tiling)`，参数顺序固定为“输入、输出、workspace、tiling”；`REGISTER_TILING_DEFAULT` 注册默认 TilingData，`GET_TILING_DATA` 解析；`KernelAdd<128>` 类用 `GlobalTensor` + `LocalTensor` + `DataCopy` + `AscendC::Add` 实现双缓冲流水的逐元素加法，`SetFlag`/`WaitFlag` 完成 MTE2/V/MTE3 事件同步 |
| `op_kernel/add_custom_tiling.h` | 定义共享 Tiling 结构体 `AddCustomTilingData { totalLength, tileNum }`，Host 写入、Kernel 读取 |

---

## 7. 注意事项

1. **数据规模约束**：默认 Tiling 参数仅支持 `totalLength = 16384`（见 1.2 节），调用时请保证输入 shape 满足 `N2 × N1 = 16384`。
2. **硬件目标一致性**：`CMakeLists.txt` 的 `ASCEND_SOC_SERIES` 与 `op_host/add_custom.cpp` 的 `AddConfig(...)` 必须一致，否则算子包与目标芯片不匹配。
3. **接口命名**：aclnn 生成的 C 接口符号名可能随 CANN 版本不同，`scripts/run_test.py` 已自动探测常见命名；若仍未命中，请用 `nm -D build/customize/libcust_opapi.so | grep -i addcustom` 查看实际符号名后在脚本中补充。
4. 本工程为交付源码工程，`build/` 目录由构建脚本生成，请勿将构建产物提交或随工程分发。
