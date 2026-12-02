# AddCustom 自定义算子工程

基于 Ascend C（CANN 自定义算子工程，`npu_op_*` CMake 接口）开发的逐元素加法算子。

## 算子规格

| 项目 | 说明 |
| --- | --- |
| 算子类型名（OpType） | `AddCustom`（CANN 驼峰命名惯例） |
| 核函数名 | `add_custom` |
| 单算子 API | `aclnnAddCustomGetWorkspaceSize` / `aclnnAddCustom` |
| 数学公式 | `z = x + y`（逐元素加法） |
| 输入 | `x`、`y`：2 维 `[N2, N1]`，`float16`，`ND` 格式 |
| 输出 | `z`：2 维 `[N2, N1]`，`float16`，`ND` 格式 |
| 并行策略 | 8 个 AI Core 多核并行，单核内按每块 8192 元素分块，TQue 双缓冲流水 |

> 说明：与官方样例不同，本工程核函数采用运行时分块 + 末核处理余数的策略，
> 支持任意 2 维 shape（元素总数不要求被核数整除），而非仅支持固定规模。

## 目录结构

```
AddCustom
├── CMakeLists.txt              // 顶层：声明算子包，添加 op_host / op_kernel 子目录
├── op_host                     // Host 侧实现
│   ├── add_custom.cpp          // 算子原型注册、Shape/DataType 推导、Tiling 实现
│   └── CMakeLists.txt          // 生成 aclnn 调用代码，编译 cust_opapi / cust_optiling
├── op_kernel                   // 核函数（Kernel）侧实现
│   ├── add_custom.cpp          // 核函数实现（多核切分 + 分块流水）
│   ├── add_custom_tiling.h     // Tiling 数据结构（Host/Kernel 共享）
│   └── CMakeLists.txt          // 编译核函数库
└── README.md

AddCustomTest                   // 配套验证工程（aclnn 两段式调用 + 结果校验）
├── CMakeLists.txt
└── main.cpp
```

## 一、构建算子包

在装有 CANN 的 Linux 环境中（例如 `/usr/local/Ascend/cann`），依次执行：

```bash
# 1. 加载 CANN 环境变量（每个新终端都要执行）
source /usr/local/Ascend/cann/set_env.sh

# 2. 【必要】替换 AI 处理器型号：
#    - 顶层 CMakeLists.txt 中的 set(ASCEND_SOC_SERIES "ascendxxx" ...)
#    - op_host/add_custom.cpp 中的 .AddConfig("ascendxxx")
#    两处需保持一致，按实际硬件替换，例如：
#    Atlas A2 系列 -> Ascend910B
#    Atlas A3 系列 -> Ascend910C
#    （具体取值以所安装 CANN 版本支持的产品形态说明为准）

# 3. 在 AddCustom 目录下单步构建
cmake -S . -B build
cmake --build build --target binary package --parallel 8
```

构建成功后，`build/` 目录下生成 `.run` 格式的自定义算子安装包
（例如 `custom_opp_ubuntu_x86_64.run`）。

## 二、部署算子包

```bash
# 在工程根目录执行安装
./build/custom_opp_*.run

# 部署后文件位于 $ASCEND_OPP_PATH/vendors/customize/ 下：
#   op_api   单算子 API 头文件与动态库（aclnn_add_custom.h、libcust_opapi.so）
#   op_impl  核函数二进制（.o）与 Tiling 动态库

# 配置单算子 API 库的运行时搜索路径
export LD_LIBRARY_PATH=/usr/local/Ascend/cann/opp/vendors/customize/op_api/lib/:${LD_LIBRARY_PATH}
```

## 三、编译并运行验证工程

```bash
cd AddCustomTest
mkdir -p build && cd build
cmake ../ -DCMAKE_SKIP_RPATH=TRUE
make
cd ..
./output/execute_add_op
```

验证工程以 `[8, 2048]` 的 float16 张量为例，调用
`aclnnAddCustomGetWorkspaceSize` + `aclnnAddCustom` 两段式接口执行算子，
并逐元素校验 `z == x + y`。输出 `test pass` 表示端到端跑通。

### 输出说明

- `test pass`：验证通过。
- `test failed` / `ACL Error`：检查 CANN 环境变量是否加载、算子包是否部署正确、
  型号占位符 `ascendxxx` 是否已替换为实际型号。
- 动态库 `not found`：检查 `LD_LIBRARY_PATH` 是否包含 `op_api/lib` 路径。

## 四、关键设计说明

1. **多核并行**：Host 侧 Tiling 通过 `SetSimdNumBlocks(8)` 启用 8 个 AI Core；
   核函数内按 `GetBlockIdx()` 将数据平均切分，最后一个核处理剩余元素，
   保证任意元素总数都能被完整、不重复地覆盖。
2. **单核分块流水**：每个核将自身数据按最多 8192 个元素分块（8192 个 half = 16KB），
   使用 `DataCopy`（MTE2 搬入）→ `Add`（V 矢量计算）→ `DataCopy`（MTE3 搬出）
   三级任务；输入输出队列深度为 2（双缓冲），搬入第 i+1 块与计算/搬出第 i 块
   自动重叠，Queue 的 EnQue/DeQue 内部完成 MTE2/V/MTE3 流水同步。
3. **Tiling 传递**：`AddCustomTilingData.totalLength`（元素总数 N2*N1）
   由 Host 侧 Tiling 函数写入，Kernel 侧通过 `GET_TILING_DATA` 反序列化获取；
   本算子不需要额外 Workspace。
4. **类型/格式**：算子原型仅注册 `DT_FLOAT16` + `FORMAT_ND`；
   `DTYPE_X/DTYPE_Y/DTYPE_Z` 宏由 `npu_op_code_gen` 根据原型注册信息在构建时自动生成。

## 五、扩展建议

- 支持更多数据类型：在算子原型注册处向 `DataType({...})` 追加类型
  （如 `ge::DT_FLOAT`、`ge::DT_BF16`），Kernel 侧无需修改（由 DTYPE 宏驱动）。
- 调整并行度：修改 Host 侧 `NUM_BLOCKS`（需 ≤ 芯片单 AI Core 数量）。
- 进一步调优：若 UB 容量允许（各型号上限不同），可继续增大 `TILE_LENGTH`
  或将 `BUFFER_NUM` 提升到 3/4，提高搬算重叠度。
