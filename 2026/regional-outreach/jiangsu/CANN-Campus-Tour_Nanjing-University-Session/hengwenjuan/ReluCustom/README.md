# ReluCustom — ReLU 算子（Ascend C）

- **算子**：ReLU，`y = max(0, x)`，逐元素计算
- **输入/输出**：一个输入 `x`，一个输出 `y`
- **Shape**：4 维 `[N4, N3, N2, N1]`，ND 格式
- **数据类型**：float16（half）
- **开发框架**：Ascend C（aclnn 工程化算子开发方式）

## 目录结构

```
ReluCustom
├── CMakeLists.txt           // 顶层工程：定义算子包（RUN 形态）
├── CMakePresets.json        // 编译配置（CANN 路径、SOC 系列）
├── build.sh                 // 一键编译脚本
├── README.md
├── op_host                  // Host 侧代码
│   ├── CMakeLists.txt
│   ├── relu_custom_tiling.h // Tiling 数据结构定义
│   └── relu_custom.cpp      // 算子原型注册、Shape 推导、Tiling 实现
└── op_kernel                // Kernel 侧代码
    ├── CMakeLists.txt
    └── relu_custom.cpp      // 核函数实现
```

## 实现要点

1. **Tiling（Host 侧，`op_host/relu_custom.cpp`）**
   - 读取输入 4D ND shape，各维相乘得到总元素数 `totalLength`；
   - 将数据切为 `mainLen`（32 的倍数，half 每向量 32 个元素）+ `tailLen`（< 32 的尾部）；
   - `mainLen` 均分给 8 个 AI Core（`NUM_BLOCKS = 8`，每块为 32 的倍数），每块内再按 Tile（≤ 32768 元素 / 64KB）循环处理；
   - 通过 `SetSimdNumBlocks(8)` 配置启动核数，workspace 为 0。

2. **Kernel（`op_kernel/relu_custom.cpp`）**
   - `DataCopy` 将 GM 数据搬入 UB → `AscendC::Relu` 向量计算 → `DataCopy` 搬回 GM；
   - 尾部（< 32 个元素）由 0 号核以标量方式处理，保证任意 shape 结果正确；
   - 入口函数 `relu_custom` 与算子类型 `ReluCustom` 按官方命名规则对应，`KERNEL_TYPE_AIV_ONLY` 表示纯 Vector 计算；
   - UB 占用：入/出队列各 64KB，共 128KB，满足 Atlas A2/A3/310 系列产品 UB 约束。

## 编译（需 Linux + 昇腾 NPU 环境 + 已安装 CANN）

```bash
# 1. 配置 CANN 环境
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 2. 一键编译（--soc 按实际芯片修改，如 ascend310p / ascend310b）
cd ReluCustom
bash build.sh --soc=ascend910b
```

编译成功后，`build_out/` 下生成算子安装包，例如 `custom_opp_ubuntu_x86_64.run`。

等价的手动编译命令：

```bash
cmake -G "Unix Makefiles" -B build_out \
    -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest \
    -DASCEND_SOC_SERIES=ascend910b \
    -Dvendor_name=customize
cmake --build build_out -j
```

## 部署

```bash
# 执行 .run 包安装（aarch64 机器为 custom_opp_ubuntu_aarch64.run）
cd build_out
./custom_opp_ubuntu_x86_64.run
# 部署位置：$ASCEND_OPP_PATH/vendors/customize/
```

## 版本适配说明

本代码基于 CANN 8.x / 9.x 的 aclnn 工程化算子开发 API（`REGISTER_TILING_DEFAULT` /
`GET_TILING_DATA` / `gert::TilingContext` / `SetSimdNumBlocks` / `ASCEND_SOC_SERIES`）。
若在 CANN 8.0.RC1 等较早版本上编译，个别接口需对应调整：
`context->GetTilingData<T>()` → `GetRawTilingData()+SaveToBuffer()`（配合 `BEGIN_TILING_DATA_DEF`
宏定义 TilingData），`SetSimdNumBlocks` → `SetBlockDim`。

## 验证

部署后可通过 aclnn 两段式接口（`aclnnReluCustomGetWorkspaceSize` / `aclnnReluCustom`，
头文件与库由工程自动生成于 `build_out` 下）编写单算子测试，或经框架入图调用，
具体参考 CANN 文档《单算子 API 调用》。
