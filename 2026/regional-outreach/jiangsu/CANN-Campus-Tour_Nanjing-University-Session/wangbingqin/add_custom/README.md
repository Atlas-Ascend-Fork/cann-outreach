# add_custom 算子（Ascend C）

## 1. 算子功能

`add_custom` 是基于 **Ascend C** 编程语言实现的自定义矢量算子，对两个 2 维输入张量 `x`、`y` 执行逐元素加法，返回输出张量 `z`：

$$z = x + y$$

### 规格说明

| 项目 | 规格 |
| :--- | :--- |
| 算子名称 | `add_custom`（OpDef 类型名：`AddCustom`） |
| 输入张量 | `x`、`y`（Required） |
| 输出张量 | `z`（Required） |
| 张量 Shape | 2 维张量 `[N2, N1]`（`x`、`y`、`z` 形状一致，支持对齐与非 32B 对齐尺寸） |
| 数据类型 | `float16`（`ge::DT_FLOAT16` / `half`） |
| 数据格式 | `ND`（`ge::FORMAT_ND`） |

### 实现要点

- **Host 侧（`op_host/`）**：
  - 全程采用 64 位整数计算总元素数与各核长度，并对 `N2 * N1` 进行乘法与向上取整溢出校验，避免超大张量场景下的静默截断或回绕。
  - 通过 `PlatformAscendC` 查询 AI Vector Core 数量与 UB 容量，按 32 Byte（16 个 `float16`）边界做多核负载均衡切分（`formerNum` / `formerLength` / `tailLength`）及单核 `tileLength` 切分，保证每核 Global Memory 起始地址 32 Byte 对齐。
  - 实现 `InferShape`（校验 2 维形状一致性并推导输出 Shape）、`InferDataType` 及 `OpDef` 原型注册（默认面向 `ascend910b`）。
- **Kernel 侧（`op_kernel/`）**：
  - 全程采用 64 位 GM 指针偏移按 Tile 绑定 `GlobalTensor`，支持大尺寸张量而无 32 位索引溢出风险。
  - 采用 Ascend C 三级流水线（`CopyIn -> Compute -> CopyOut`）与双缓冲（`BUFFER_NUM = 2`），重叠数据搬运与矢量 `Add` 计算。
  - 对 32 Byte 对齐块使用高效 `DataCopy`，对最后一个核可能出现的非 32 Byte 对齐尾块统一使用 `DataCopyPad` 按精确字节数读写，严格不越过 `coreLength` 边界。

---

## 2. 工程目录结构

```text
add_custom/
├── op_host/
│   ├── CMakeLists.txt        # Host 侧（Tiling / OpProto / ACLNN）构建配置
│   ├── add_custom.cpp        # 算子原型注册、Shape/DataType 推导与 Tiling 实现
│   └── add_custom_tiling.h   # Host 与 Kernel 共用的 64 位 TilingData 结构定义
├── op_kernel/
│   ├── CMakeLists.txt        # Kernel 侧构建配置
│   └── add_custom.cpp        # Ascend C 核函数实现（三级流水 + 双缓冲）
├── scripts/
│   ├── gen_data.py           # 生成 2D [N2, N1] float16 输入与 Golden 参考数据
│   ├── verify_result.py      # 二进制输出与 Golden 精度比对脚本
│   └── test_add_custom.py    # 基于 ctypes 调用 ACLNN 两段式接口的端到端验证与 CPU 自检脚本
├── build.sh                  # 一键编译构建脚本
├── CMakeLists.txt            # 顶层 CMake 构建配置
└── README.md                 # 算子说明文档
```

---

## 3. 适用环境

- **硬件平台**：华为昇腾 Atlas A2 系列 AI 处理器（`ascend910b`，原生支持 `DataCopyPad` 以精确处理任意非 32B 对齐尺寸）；如需适配其他型号，请同步调整 `op_host/add_custom.cpp` 中的 `AddConfig` 与编译参数 `ASCEND_SOC_SERIES`。
- **软件栈**：
  - Linux 操作系统（x86_64 或 aarch64）
  - 华为 CANN 工具包（CANN 8.x 及以上，包含 Ascend C 编译器、ASC CMake 模块及 ACLNN 运行时库）
  - CMake >= 3.19.0、GCC >= 7.3.0
  - Python >= 3.8、NumPy（验证脚本仅依赖标准库 `ctypes` 与 NumPy，无需额外安装 PyTorch/torch_npu）

---

## 4. 编译命令

1. 加载 CANN 环境变量（根据实际安装路径调整）：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

2. 使用构建脚本一键编译（默认目标芯片为 `ascend910b`）：

```bash
bash build.sh
# 或显式指定目标 AI 处理器系列
bash build.sh ascend910b
```

也可以手动调用 CMake 构建：

```bash
cmake -S . -B build_out \
    -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_SOC_SERIES=ascend910b \
    -DASCEND_CANN_PACKAGE_PATH="${ASCEND_HOME_PATH}" \
    -Dvendor_name=customize
cmake --build build_out --target binary package --parallel "$(nproc)"
```

3. 安装生成的自定义算子包（部署至 `$ASCEND_OPP_PATH/vendors/customize/`）：

```bash
./build_out/custom_opp_*.run
```

---

## 5. 验证方法

### 方式一：基于 ACLNN 两段式 C-API 的 NPU 端到端验证（需昇腾 NPU 环境）

完成编译与算子包安装后，确保 `LD_LIBRARY_PATH` 包含 CANN 运行时库及自定义算子 `op_api/lib` 目录，然后运行验证脚本：

```bash
export LD_LIBRARY_PATH="${ASCEND_OPP_PATH}/vendors/customize/op_api/lib:${LD_LIBRARY_PATH}"
python3 scripts/test_add_custom.py --device 0
# 也可通过 --opapi-lib 显式指定 libcust_opapi.so 路径
```

脚本会在启动时一次性加载 `libascendcl.so`、`libopapi.so` 与 `libcust_opapi.so`，通过 `ctypes` 直接调用 `aclnnAddCustomGetWorkspaceSize` + `aclnnAddCustom` 两段式接口，覆盖对齐与非 32B 对齐的多组 2D `[N2, N1]` `float16` 测试用例，并与 CPU 参考结果比对（`rtol=1e-3, atol=1e-3`），逐项输出 `PASS` / `FAIL`。

若当前机器无 NPU，可先运行本地参考自检（仅验证数学参考逻辑与脚本语法，不调用 NPU）：

```bash
python3 scripts/test_add_custom.py --cpu-check
```

### 方式二：离线数据生成与二进制结果比对

```bash
# 1. 生成 2D [N2, N1] float16 输入文件与 Golden 参考输出
python3 scripts/gen_data.py --n2 128 --n1 256 --out-dir ./test_data

# 2. 在 NPU 上运行自定义算子并将输出保存为 ./test_data/output_z.bin 后执行比对
python3 scripts/verify_result.py \
    --output ./test_data/output_z.bin \
    --golden ./test_data/golden.bin
```
