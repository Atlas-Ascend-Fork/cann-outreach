# AddCustom 算子（Ascend C）

基于 Ascend C 实现的逐元素加法自定义算子，在 Atlas A2（Ascend 910B）系列 AI 处理器上运行。

## 算子定义

| 项目 | 说明 |
|------|------|
| 算子名称 | `add_custom`（OpDef 注册名 `AddCustom`） |
| 功能 | 对输入张量 `x`、`y` 执行逐元素加法，输出 `z` |
| 数学公式 | `z = x + y` |
| Shape | 2 维，`[N2, N1]` |
| 数据类型 | `float16` |
| 数据格式 | `ND` |

## 工程结构

```text
add_custom/
├── build.sh                     # 编译入口脚本
├── CMakeLists.txt               # 算子工程 CMake
├── op_host/                     # host 侧实现
│   ├── add_custom.cpp           # Tiling 实现、shape/类型推导、算子原型注册（OP_ADD）
│   ├── add_custom_tiling.h      # TilingData 结构定义与注册
│   └── CMakeLists.txt
├── op_kernel/                   # kernel 侧实现（Ascend C）
│   ├── add_custom.cpp           # 核函数 add_custom + KernelAdd 流水线实现
│   └── CMakeLists.txt
└── examples/
    └── test_add_custom.cpp      # 单算子调用测试用例
```

## 实现说明

- **kernel 侧**（`op_kernel/add_custom.cpp`）：核函数 `add_custom` 通过 `GET_TILING_DATA` 读取 host 下发的切分参数；`KernelAdd` 类实现 `CopyIn → Compute → CopyOut` 三级流水，`VECIN/VECOUT` 队列双缓冲（`BUFFER_NUM = 2`）隐藏搬运时延；核心计算使用 `AscendC::Add(zLocal, xLocal, yLocal, length)` 完成逐元素加法。
- **多核切分**：host 侧 `TilingFunc` 设置 `BLOCK_DIM = 8` 个核，`totalLength = N2 * N1` 均分到各核，余数由前若干个核各多处理 1 个元素；核内再分 `TILE_NUM = 8` 块循环处理，tile 长度按 32B 对齐。
- **host 侧**（`op_host/add_custom.cpp`）：注册输入 `x`、`y` 与输出 `z`（均为 `DT_FLOAT16` + `FORMAT_ND`）；`InferShape` 将输入 shape 直接赋给输出；通过 `REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)` 注册 Tiling 结构。

## 编译

```bash
# 前置：安装 CANN Toolkit 并 source 环境脚本
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh

cd add_custom
./build.sh            # 编译产物输出到 build_out/
```

## 验证

编译部署算子后，在设备上运行 `examples/test_add_custom.cpp` 编译出的测试程序：
构造 `x[4][1024]`、`y[4][1024]` 的 float16 随机输入，校验输出 `z == x + y`（误差阈值 1e-3），输出 `TEST PASSED` 即验证通过。

## 约束与假设

- 代码基于 CANN 8.x 的算子开发范式（`gert::TilingContext`、`OpDef`/`OP_ADD`、`REGISTER_TILING_DATA_CLASS`），若使用其他 CANN 版本，host 侧接口签名可能需按对应版本文档微调。
- `AICore().AddConfig("ascend910b")` 指定目标芯片，请按实际硬件型号调整。
- 要求 shape 为 2 维 `[N2, N1]`；传入其他维度时总数据量仍可正确计算，但建议在构图前校验。
