# add_custom 算子（Ascend C）

对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`，数学公式为 `z = x + y`。

| 项目 | 规格 |
| --- | --- |
| 算子名称 | `add_custom` |
| 输入 | `x`、`y`（2 维，`[N2, N1]`） |
| 输出 | `z`（与 `x` 同 Shape、同类型） |
| 数据类型 | `float16` |
| 数据格式 | `ND` |
| 开发框架 | Ascend C（CANN 工程化自定义算子） |

## 目录结构

```
add_custom/
├── build.sh                  // 编译入口脚本
├── CMakeLists.txt            // 工程 CMakeLists.txt
├── op_host/                  // Host 侧实现
│   ├── add_custom.cpp        // 算子原型注册、Shape/DataType 推导、Tiling 实现
│   └── CMakeLists.txt
├── op_kernel/                // Kernel 侧实现
│   ├── add_custom.cpp        // 算子核函数实现（z = x + y）
│   ├── add_custom_tiling.h   // Tiling 数据结构定义（Host/Kernel 共享）
│   └── CMakeLists.txt
└── add_custom_test/          // aclnn 单算子 API 调用验证示例
    ├── main.cpp
    └── CMakeLists.txt
```

## 实现要点

- **Tiling**：Host 侧 `TilingFunc` 取输入 `x` 的总元素数（`N2 * N1`）作为 `totalLength`，
  通过 `SetSimdNumBlocks(8)` 指定 8 个核参与计算，每核内再分 8 个 tile（`tileNum`）。
- **Kernel**：`GetBlockNum()` 个核均分数据（向上取整、含尾部处理，任意 Shape 不丢数据）；
  每核内按 tile 分块，`TPipe`/`TQue` 管理 UB 缓冲，`DataCopy` 完成 GM↔UB 搬运，
  `Add(zLocal, xLocal, yLocal, length)` 完成向量加法；非对齐尾块由"前 n 个数据"接口内部
  自动处理（Counter 模式掩码）。
- **原型注册**：`OpDef` 声明 `x`、`y`、`z` 均为 `DT_FLOAT16` + `FORMAT_ND`，
  `InferShape` 输出 Shape 跟随输入 `x`，`InferDataType` 输出类型跟随输入 `x`。

## 编译

前置条件：已安装 CANN 并加载环境变量。

```bash
source /usr/local/Ascend/cann/set_env.sh
cd add_custom
./build.sh ascend910b        # 参数为 AI 处理器型号，默认 ascend910b
```

或直接使用 cmake：

```bash
cmake -S . -B build -DASCEND_SOC_SERIES=ascend910b
cmake --build build --target binary package --parallel 8
```

> `ASCEND_SOC_SERIES` 需与 `op_host/add_custom.cpp` 中 `AddConfig` 注册的型号一致，
> 请按实际硬件调整（当前已注册 `ascend910b` / `ascend910b3` / `ascend310p`）。

## 部署

```bash
./build/custom_opp_*.run
export LD_LIBRARY_PATH=/usr/local/Ascend/cann/opp/vendors/customize/op_api/lib/:${LD_LIBRARY_PATH}
```

安装后算子库部署到 `$ASCEND_OPP_PATH/vendors/customize/`（含 `op_api`、`op_impl` 等目录）。

## 验证

在 `add_custom_test` 目录下编译并运行 aclnn 调用示例：

```bash
cd add_custom_test
mkdir -p build && cd build
cmake ../ -DCMAKE_SKIP_RPATH=TRUE
make
cd ..
./output/execute_add_op
```

程序构造 `[8, 2048]` 的 float16 输入，执行算子后逐元素比对，输出 `test pass` 即验证成功。
