# AddCustom 自定义算子（自定义算子工程 / msopgen 结构）

逐元素加法 **z = x + y**：x, y, z 均为 2D [N2, N1]，float16 (fp16)，ND 格式。

> 本工程已完整（取自 CANN 官方样例 FrameworkLaunch/AddCustom，与 msopgen 生成结构一致），
> op_host / op_kernel 代码已符合上述规格，无需修改，可直接编译。

## 与 Kernel 直调工程的区别

| 结构 | 说明 |
|---|---|
| `op_host/ op_kernel/ scripts/ build.sh`（本目录对应的结构） | **msopgen 生成的自定义算子工程**，算子经 CANN 编译部署后可被 PyTorch/MindSpore 等框架以 aclnn 方式调用，也是课程作业常用的标准结构 |
| `add_custom/`（上一级目录，Kernel直调） | 单目录 CMake 工程，用 `<<<>>>` 直接启动核函数，适合快速验证，无算子框架 |

## 使用步骤（在有昇腾 NPU + CANN 的 Linux 机器上）

### 1. 用 msopgen 生成工程（build.sh / cmake / scripts 均自动生成，勿手写）

```bash
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh

msopgen gen -i add_custom.json -c ai_core-Ascend910B -lan cpp -out ./AddCustom
# -c 后面换成实际芯片型号：npu-smi info 查询，如 Ascend310P3 / Ascend910B3 等
```

生成的工程结构（与你截图一致）：

```
AddCustom
├── build.sh
├── CMakeLists.txt
├── CMakePresets.json
├── cmake/
├── framework/
├── op_host/
│   ├── add_custom.cpp        # [需修改] 只改 TilingFunc
│   ├── add_custom_tiling.h   # [需修改] 整体替换
│   └── CMakeLists.txt
├── op_kernel/
│   ├── add_custom.cpp        # [需修改] 整体替换
│   └── CMakeLists.txt
└── scripts/
```

### 2. 填入本目录提供的 3 个文件

- `op_kernel/add_custom.cpp` ← 本目录 `op_kernel/add_custom.cpp`（整体替换）
- `op_host/add_custom_tiling.h` ← 本目录 `op_host/add_custom_tiling.h`（整体替换）
- `op_host/add_custom.cpp`：保留 msopgen 生成的其他代码，**只把 `TilingFunc` 函数替换为**：

```cpp
namespace optiling {
const uint32_t BLOCK_DIM = 8;
const uint32_t TILE_NUM = 8;
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    TilingData tiling;
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();
    context->SetBlockDim(BLOCK_DIM);
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(TILE_NUM);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling
```

InferShape（输出 shape = 输入 shape）与算子原型注册代码由 msopgen 自动生成，无需修改。

### 3. 编译部署

```bash
bash build.sh -v Ascend910B      # -v 值与芯片型号一致；新版本工程也可直接 bash build.sh（读 CMakePresets.json）
```

编译产物在 `build_out/` 下（自定义算子包 `custom_opp_*.run`），按提示安装部署。

### 4. 运行验证

部署后即可通过 aclnn 接口（如 `aclnnAddCustom`）或 PyTorch (`torch_npu` 的 `torch.ops` 路径) 调用；
课程自带的验证脚本（如 `scripts/` 下或老师提供的 test 程序）会以 [N2, N1] 的 fp16 张量调用本算子。

## Tiling 约束

- `totalLength = N2 * N1` 需能被 `BLOCK_DIM × TILE_NUM × BUFFER_NUM`（默认 8×8×2=128）整除；
- 修改 BLOCK_DIM / TILE_NUM 在 `op_host/add_custom.cpp` 的 TilingFunc 中进行。
