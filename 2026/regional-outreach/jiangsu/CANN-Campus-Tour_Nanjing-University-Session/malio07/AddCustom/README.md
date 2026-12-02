# AddCustom 自定义算子（z = x + y）

在华为昇腾 Ascend / CANN 上实现的**逐元素加法**自定义算子。基于 CANN 7.0+ 主推的
**Ascend C（端到端，`-lan cpp`）** 开发方式，kernel 编程模型（`Add` / `DataCopy` /
`TQue` 队列）与 TBE TIK 一脉相承。工程结构、代码与华为官方 `Ascend samples`
仓库中的 `AddCustom` 样例保持一致。

> 说明：本目录为**交付源码 + 集成指引**。CANN 算子工程必须在
> **Linux + 昇腾 NPU + CANN toolkit** 环境编译验证（当前 Windows 开发机无 CANN/NPU，
> 无法在此编译）。下面给出完整的生成、编译、部署、测试流程。

---

## 1. 算子规格

| 项 | 内容 |
| --- | --- |
| 算子名称（OpType） | `AddCustom` |
| 功能 | 对两个输入张量 `x`、`y` 执行逐元素加法，返回 `z` |
| 数学公式 | `z = x + y`（element-wise） |
| 输入 | `x`（fp16, ND，2D）、`y`（fp16, ND，2D） |
| 输出 | `z`（fp16, ND，2D，shape 与输入一致） |
| Shape | 2 维，如 `[N2, N1]`（动态 shape，输出 shape = 输入 shape） |
| 数据类型 | `float16`（`DT_FLOAT16`） |
| 数据格式 | `ND`（`FORMAT_ND`） |
| 主要 API | `DataCopy`（搬运）、`Add`（矢量双目加法）、`EnQue`/`DeQue`（队列） |
| 核函数名 | `add_custom` |

## 2. 需求对照

| 需求 | 实现位置 | 状态 |
| --- | --- | --- |
| 算子名称 `add_custom` / OpType `AddCustom` | `op_host/add_custom.cpp`（`OP_ADD(AddCustom)`）、`op_kernel/add_custom.cpp`（`void add_custom(...)`） | ✅ |
| `z = x + y` 逐元素加 | `op_kernel/add_custom.cpp` → `Compute()` 中 `Add(zLocal, xLocal, yLocal, tileLength)` | ✅ |
| Shape 2D（`[N2, N1]`），动态 | `op_host/add_custom.cpp` → `InferShape`（输出 shape = 输入 shape）；`AddCustom_case.json` 用例 shape `[8, 2048]` | ✅ |
| 数据类型 `float16` | 原型注册 `.DataType({ge::DT_FLOAT16})`；`add_custom.json` `"type": ["fp16"]` | ✅ |
| 数据格式 `ND` | 原型注册 `.Format({ge::FORMAT_ND})`；`add_custom.json` `"format": ["ND"]` | ✅ |

## 3. 目录结构

```
AddCustom/
├── README.md                          // 本文件
├── add_custom.json                    // 算子原型定义（msopgen 输入）
├── op_host/                           // Host 侧实现
│   ├── add_custom.cpp                 // 原型注册 + InferShape(shape推导) + TilingFunc
│   └── add_custom_tiling.h            // TilingData 结构定义
├── op_kernel/                         // Device 侧（核函数）实现
│   └── add_custom.cpp                 // KernelAdd 类：Init / Process / CopyIn / Compute / CopyOut
└── AddCustom_st/
    └── AddCustom_case.json            // ST 测试用例（2D / fp16 / ND）
```

> 说明：`build.sh`、`cmake/`、`CMakeLists.txt`、`CMakePresets.json`、`framework/`、
> `scripts/` 等由 `msopgen` **自动生成**的模板文件不在本目录内，执行第 4 步的
> `msopgen gen` 后即可获得，无需手写。

## 4. 工程生成、编译、部署、测试（Linux + NPU）

设 CANN 安装目录为 `${INSTALL_DIR}`（如 `$HOME/Ascend/ascend-toolkit/latest`），
`<soc_version>` 为昇腾 AI 处理器型号（用 `npu-smi info` 查询，如 `ascend910b`）。

### 4.1 用 msopgen 生成算子工程骨架

```bash
${INSTALL_DIR}/python/site-packages/bin/msopgen gen \
    -i <本目录>/add_custom.json \
    -c ai_core-<soc_version> \
    -lan cpp \
    -out <输出目录>/AddCustom
```

生成后，`<输出目录>/AddCustom` 即为完整工程骨架（含 `build.sh`、`cmake/` 等）。

### 4.2 用本目录代码覆盖生成的对应文件

将本目录的三个核心文件覆盖到生成工程中的同名文件（内容一致，直接覆盖即可）：

```bash
cp <本目录>/op_kernel/add_custom.cpp   <输出目录>/AddCustom/op_kernel/add_custom.cpp
cp <本目录>/op_host/add_custom.cpp     <输出目录>/AddCustom/op_host/add_custom.cpp
cp <本目录>/op_host/add_custom_tiling.h <输出目录>/AddCustom/op_host/add_custom_tiling.h
```

### 4.3 编译

修改 `<输出目录>/AddCustom/CMakePresets.json` 中
`ASCEND_CANN_PACKAGE_PATH` 为 CANN 实际安装路径（如 `/usr/local/Ascend/latest`），然后：

```bash
cd <输出目录>/AddCustom
./build.sh
```

成功后在 `build_out/` 下生成自定义算子安装包，如 `custom_opp_ubuntu_x86_64.run`。

### 4.4 部署

```bash
./build_out/custom_opp_ubuntu_x86_64.run
# 若需指定安装路径：
# ./build_out/custom_opp_ubuntu_x86_64.run --install-path=<path>
# 此时使用前需 source <path>/vendors/<vendor_name>/bin/set_env.bash
```

部署后算子文件位于 OPP 库 `vendors/<vendor_name>/` 下（`op_proto`、`op_impl`、
`kernel`、`op_tiling` 等子目录）。

### 4.5 ST 测试（硬件运行验证）

```bash
export DDK_PATH=${INSTALL_DIR}
export NPU_HOST_LIB=${INSTALL_DIR}/runtime/lib64/stub

cd ${INSTALL_DIR}/python/site-packages/bin
./msopst run -i <本目录>/AddCustom_st/AddCustom_case.json -soc <soc_version> -out <输出目录>/AddCustom_st
```

查看 `AddCustom_st/<时间戳>/st_report.json` 得到逐用例结果（期望 `success count = 1`）。

## 5. 关键实现说明

### 5.1 核函数（`op_kernel/add_custom.cpp`）

采用昇腾矢量编程的**三级流水**范式，由 `Process()` 驱动，双缓冲（`BUFFER_NUM = 2`）
使"搬入 / 计算 / 搬出"三条流水重叠执行：

| 阶段 | 函数 | 作用 |
| --- | --- | --- |
| 初始化 | `Init` | 计算 `blockLength`/`tileLength`，用 `SetGlobalBuffer` 绑定各核的 GM 区间，`pipe.InitBuffer` 为队列分配 UB 内存 |
| 搬入 | `CopyIn` | `DataCopy` 把 GM 数据拷入 `VECIN` 队列的 `LocalTensor`，`EnQue` |
| 计算 | `Compute` | `DeQue` 取出 `x`/`y`，调用双目指令 `Add(z, x, y, tileLength)` 得 `z`，`EnQue` 到 `VECOUT`，`FreeTensor` |
| 搬出 | `CopyOut` | `DeQue` 取 `z`，`DataCopy` 写回 GM，`FreeTensor` |

`Add(zLocal, xLocal, yLocal, tileLength)` 即需求中的 **`z = x + y`** 逐元素加法。
核入口 `add_custom` 通过 `GET_TILING_DATA` 取 host 侧算好的 `totalLength`/`tileNum`。

### 5.2 Tiling（`op_host/add_custom.cpp` + `add_custom_tiling.h`）

- `TilingData` 含 `totalLength`（总元素数）、`tileNum`（每核分块数）两个字段。
- `TilingFunc` 取 `GetInputTensor(0)->GetShapeSize()` 得总长，`SetBlockDim(BLOCK_DIM=8)`
  设置参与的核数，`SetTilingKey(1)` 选定 kernel 分支；不申请 workspace。
- 核侧按 `totalLength / GetBlockNum()` 得到每核处理量，再按 `tileNum`、`BUFFER_NUM` 切分。

### 5.3 Shape 推导（`op_host/add_custom.cpp`）

`InferShape` 将输入 `x` 的 shape 直接赋给输出 `z`（逐元素算子输出与输入同 shape），
支持任意（含 2D `[N2, N1]`）动态 shape。原型注册中 `x`/`y`/`z` 均限定 `DT_FLOAT16`
与 `FORMAT_ND`，从原型库层面保证与需求一致。

## 6. CANN 版本适配要点

| 事项 | 说明 |
| --- | --- |
| 支持芯片 | 代码注册了 `ascend910 / ascend310p / ascend310b / ascend910b`；按你的实际芯片保留对应 `AddConfig`，`-c ai_core-<soc_version>` 用实际型号 |
| TBE DSL 的 target 写法 | 若走 TBE DSL（第 7 节），CANN 8.3+ 中 `tvm.target.cce()` 已废弃，请改用 `with tvm.target.Target("cce", host="cce"):`（本对照实现已用新写法） |
| 数据类型/格式 | 原型、json、ini、测试用例四处均为 `float16` / `ND`，修改时需四处同步 |
| 工程模板 | 本实现对应 `msopgen ... -lan cpp` 生成的 **Ascend C** 工程（`op_kernel` + `op_host`）；若你用的是不带 `-lan cpp` 的 **TBE** 工程模板，请参考第 7 节对照实现 |
| 路径 | 所有 `${INSTALL_DIR}` / `ASCEND_CANN_PACKAGE_PATH` / `DDK_PATH` 等按 CANN 实际安装路径替换 |

## 7. TBE DSL 对照实现（可选，针对 TBE 工程模板）

如果你的算子工程是用 `msopgen` **不带 `-lan cpp`**（即 TBE Python 模板，
目录为 `op_proto/*.h,*.cc` + `tbe/impl/*.py` + `tbe/op_info_cfg/.../*.ini`）生成的，
可用下列 TBE DSL 写法实现同样的 `z = x + y`（fp16 / ND）。核心计算调用
`tbe.dsl.vadd(lhs, rhs)`（要求两输入 shape 一致，故先 `broadcast` 对齐）。

**`op_proto/add_custom.h`**（算子注册）

```cpp
#ifndef GE_OPS_OP_PROTO_ADD_CUSTOM_H_
#define GE_OPS_OP_PROTO_ADD_CUSTOM_H_
#include "graph/operator_reg.h"
namespace ge {
REG_OP(AddCustom)
    .INPUT(x, TensorType({DT_FLOAT16}))
    .INPUT(y, TensorType({DT_FLOAT16}))
    .OUTPUT(z, TensorType({DT_FLOAT16}))
    .OP_END_FACTORY_REG(AddCustom)
}
#endif // GE_OPS_OP_PROTO_ADD_CUSTOM_H_
```

**`op_proto/add_custom.cc`**（校验 + shape 推导）

```cpp
#include "add_custom.h"
namespace ge {
IMPLEMT_COMMON_INFERFUNC(AddCustomInferShape)
{
    const auto &x_desc = op.GetInputDescByName("x");
    auto z_desc = op.GetOutputDescByName("z");
    z_desc.SetShape(x_desc.GetShape());
    z_desc.SetDataType(x_desc.GetDataType());
    z_desc.SetFormat(x_desc.GetFormat());
    (void)op.UpdateOutputDesc("z", z_desc);
    return GRAPH_SUCCESS;
}
IMPLEMT_VERIFIER(AddCustom, AddCustomVerify)
{
    if (op.GetInputDescByName("x").GetDataType() != op.GetInputDescByName("y").GetDataType()) {
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}
}
```

**`tbe/impl/add_custom.py`**（TBE DSL 计算实现）

```python
import tbe
from tbe import tvm
from tbe import dsl
from tbe.common.utils import para_check
from tbe.common.utils import shape_util
from functools import reduce

SHAPE_SIZE_LIMIT = 2147483648

@tbe.common.register.register_op_compute("add_custom", op_mode="static")
def add_custom_compute(input_x, input_y, output_z, kernel_name="add_custom"):
    shape_x = shape_util.shape_to_list(input_x.shape)
    shape_y = shape_util.shape_to_list(input_y.shape)
    shape_x, shape_y, shape_max = shape_util.broadcast_shapes(
        shape_x, shape_y,
        param_name_input1="input_x", param_name_input2="input_y")
    shape_size = reduce(lambda a, b: a * b, shape_max[:])
    if shape_size > SHAPE_SIZE_LIMIT:
        raise RuntimeError("the shape is too large to calculate")
    input_x = dsl.broadcast(input_x, shape_max)
    input_y = dsl.broadcast(input_y, shape_max)
    res = dsl.vadd(input_x, input_y)          # z = x + y
    return res

@para_check.check_op_params(para_check.REQUIRED_INPUT, para_check.REQUIRED_INPUT,
                            para_check.REQUIRED_OUTPUT, para_check.KERNEL_NAME)
def add_custom(input_x, input_y, output_z, kernel_name="add_custom"):
    shape_x = input_x.get("shape")
    shape_y = input_y.get("shape")
    check_tuple = ("float16",)
    input_data_type = input_x.get("dtype").lower()
    if input_data_type not in check_tuple:
        raise RuntimeError("only support %s while dtype is %s" %
                           (",".join(check_tuple), input_data_type))
    shape_x, shape_y, shape_max = shape_util.broadcast_shapes(
        shape_x, shape_y,
        param_name_input1="input_x", param_name_input2="input_y")
    data_x = tvm.placeholder(shape_x, name="data_1", dtype=input_data_type)
    data_y = tvm.placeholder(shape_y, name="data_2", dtype=input_data_type)
    res = add_custom_compute(data_x, data_y, output_z, kernel_name)
    # 注：CANN 8.3+ 请用新写法；旧版本可用 with tvm.target.cce():
    with tvm.target.Target("cce", host="cce"):
        schedule = dsl.auto_schedule(res)
    config = {"name": kernel_name, "tensor_list": (data_x, data_y, res)}
    dsl.build(schedule, config)
```

**`tbe/op_info_cfg/ai_core/<soc_version>/add_custom.ini`**（算子信息库）

```ini
[AddCustom]
input0.name=x
input0.dtype=float16
input0.paramType=required
input0.format=ND
input1.name=y
input1.dtype=float16
input1.paramType=required
input1.format=ND
output0.name=z
output0.dtype=float16
output0.paramType=required
output0.format=ND
opFile.value=add_custom
opInterface.value=add_custom
```

## 8. 已知限制与说明

- **动态 shape 上限**：核函数 `totalLength / GetBlockNum()` 与 tiling 切分要求
  总长能被核数、`tileNum`、`BUFFER_NUM` 整除以获得最优性能；对不能整除的 shape，
  建议调整 `BLOCK_DIM`/`TILE_NUM` 或改用带边界判断的 tiling（官方样例为定长演示）。
- **精度**：`float16` 下逐元素加存在正常舍入误差，ST 测试按 NPU 对比阈值判定。
- **未含框架适配插件**：若要把该算子接入 TensorFlow/PyTorch/ONNX 网络，还需在
  `framework/` 下补充对应 parser 插件（单算子调用 / AscendCL 场景无需）。
- **本交付未在本机编译**：当前 Windows 开发机无 CANN/NPU，以上代码按华为官方
  `AddCustom` 样例编写，需在 Linux + 昇腾 NPU + CANN 环境按第 4 节流程编译验证。

