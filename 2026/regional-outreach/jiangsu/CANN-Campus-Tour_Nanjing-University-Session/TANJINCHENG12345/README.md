# add_custom 算子（Ascend C）

对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`。

## 1. 算子规格

| 项目 | 说明 |
| --- | --- |
| 算子名称（OpType） | `AddCustom`（Kernel 入口名为 `add_custom`，二者遵循 CANN 命名转换规则） |
| 数学公式 | `z = x + y`（逐元素加法） |
| 输入 | `x`、`y`：2 维 `[N2, N1]`，`float16`，`ND` |
| 输出 | `z`：2 维 `[N2, N1]`，`float16`，`ND`（与输入 shape/dtype 一致） |
| 开发框架 | Ascend C（CANN 8.x 自定义算子工程模板） |

## 2. 工程结构

```
AddCustom
├── CMakeLists.txt            // 算子工程顶层 CMakeLists.txt
├── CMakePresets.json         // 编译配置项（芯片型号、厂商名）
├── build.sh                  // 编译入口脚本
├── op_host                   // Host 侧实现
│   ├── add_custom.cpp        // [已实现] 算子原型注册、Shape/DataType 推导、Tiling 实现
│   ├── add_custom_tiling.h   // [已实现] TilingData 结构定义（Host/Kernel 共用）
│   └── CMakeLists.txt        // Host 侧 CMakeLists 文件
└── op_kernel                 // Kernel 侧实现
    ├── add_custom.cpp        // [已实现] 算子核函数实现
    └── CMakeLists.txt        // Kernel 侧 CMakeLists 文件
```

> 说明：使用 `msOpGen` 工具生成的工程还包含 `cmake/`、`scripts/`、`framework/` 目录，
> 本工程采用 CANN 软件包内置的 `ascendc_kernel_cmake`（`find_package(ASC ...)`）方式编译，
> 无需 `cmake/` 与 `scripts/` 目录；单算子模型文件生成不依赖 `framework/` 适配插件，故未包含。
> 也可以直接用 msOpGen 生成工程骨架，再将其中的 `op_host`、`op_kernel` 内容替换为本工程对应文件。

## 3. 实现设计

### 3.1 Tiling 策略（op_host/add_custom.cpp）

- 参与计算核数 `BLOCK_DIM = 8`（`context->SetBlockDim(8)`）；
- 每核数据量 = `ceil(总元素数 / 8)`，再向上对齐到 `16` 个 half 元素（32B），
  保证各核 GM 起始地址满足 DMA 32B 对齐；
- 每核 tile 数 = `ceil(每核数据量 / TILE_LENGTH)`，`TILE_LENGTH = 1024` 个 half 元素（2KB）；
- TilingData 通过 `SaveToBuffer` 序列化后随算子下发到 Kernel。

### 3.2 Kernel 策略（op_kernel/add_custom.cpp）

- **多核并行**：Kernel 中按与 Host 侧一致的策略重新推导本核切片
  （`coreOffset = coreLength * GetBlockIdx()`），最后一个核自动只处理剩余数据；
  数据量不足核数时，多余核直接跳过，不会越界；
- **双缓冲流水线**：`CopyIn → Compute → CopyOut` 三级流水，
  `inQueueX / inQueueY`（VECIN）与 `outQueueZ`（VECOUT）各配 2 块缓冲，
  UB 占用约 3 × 2 × 2KB = 12KB，满足 32KB 上限；
- **尾部处理**：每核最后一个 tile 通过 `GetTileLen()` 取真实长度，
  因此对任意 `[N2, N1]` shape（不要求整除）均正确；
- 计算调用 Ascend C 矢量基础算术接口 `Add(zLocal, xLocal, yLocal, len)` 完成 `z = x + y`。

## 4. 编译与部署

前置条件：已安装 CANN 并执行 `source /usr/local/Ascend/ascend-toolkit/set_env.bash`；
已确认本机芯片型号（`npu-smi info`）。

编译前需要把芯片占位符替换为实际型号（两处保持一致）：

1. `CMakePresets.json` 中 `ASCEND_COMPUTE_UNIT`（示例值 `ascendxxxyy` → 如 `Ascend910B`、`Ascend310P`）；
2. `op_host/add_custom.cpp` 中 `this->AICore().AddConfig("ascendxxx")`（替换为同一型号）。

然后执行：

```bash
cd AddCustom
./build.sh
# 等价于：
# cmake -S . -B build_out --preset=default
# cmake --build build_out --target binary -j$(nproc)
# cmake --build build_out --target package -j$(nproc)
```

编译成功后在 `build_out/` 下生成自定义算子安装包 `custom_opp_<os>_<arch>.run`，部署：

```bash
./build_out/custom_opp_<os>_<arch>.run --install-path=<path>
# 使用前生效：
source <path>/vendors/customize/bin/set_env.bash   # 将安装路径追加到 ASCEND_CUSTOM_OPP_PATH
```

> 若使用 msOpGen 生成的工程骨架（自带 `build.sh`/`cmake/`/`scripts/`），直接执行
> 该骨架下的 `./build.sh` 即可，流程相同。

## 5. 调用示例（aclnn 单算子）

编译后 `npu_op_code_gen` 会生成 `aclnn_add_custom.h`，Host 程序可按标准 aclnn 三步调用：

```cpp
#include "acl/acl.h"
#include "aclnn_add_custom.h"   // 由 npu_op_code_gen 生成

// 1) 创建执行器，查询 workspace 大小
uint64_t workspaceSize = 0;
aclOpExecutor* executor = aclnnAddCustomGetWorkspaceSize(xInfo, yInfo, zInfo, workspaceSize);

// 2) 申请 workspace 并执行算子
void* workspacePtr = nullptr;
if (workspaceSize > 0) {
    (void)aclrtMalloc(&workspacePtr, workspaceSize);
}
aclError ret = aclnnAddCustom(workspacePtr, workspaceSize, executor, stream);

// 3) 回收资源
aclrtFree(workspacePtr);
aclOpExecutorDestroy(executor);
```

其中 `xInfo / yInfo / zInfo` 为 `aclDataInfo`，dtype 均为 `ACL_FLOAT16`，
shape 为 2 维 `[N2, N1]`，format 均为 `ACL_FORMAT_ND`。

## 6. 功能验证建议

- 生成测试数据：`x`、`y` 各 8 × 2048 个 float16 随机数（可用 numpy `astype(np.float16).tobytes()` 保存为 `.bin`）；
- 将 `x`、`y` 拷入 Device 显存，调用算子得到 `z`；
- 与 CPU 参考结果 `z_ref = x + y`（float16 加法）逐元素对比，误差应为 0（同精度加法逐位一致）；
- 建议补充边界用例：`[1, 1]`、`[8, 2047]`（不整除 32B/核数的尾部）、`[2, 1024]` 等，验证多核尾部处理逻辑。
