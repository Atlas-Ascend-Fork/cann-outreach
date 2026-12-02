# Relu算子（AscendC）

## 1. 算子功能

Relu（Rectified Linear Unit）算子对输入张量逐元素执行激活函数计算：

```
y = max(0, x)
```

| 项目 | 说明 |
| --- | --- |
| 算子名称 | Relu |
| 输入 | `x`，1个张量 |
| 输出 | `y`，1个张量 |
| Shape | 4维：`[N4, N3, N2, N1]`（ND连续排布） |
| 数据类型 | float16 |
| 数据格式 | ND |
| 计算单元 | Vector单元，逐元素指令 `AscendC::Relu` |

### Tiling策略

- Host侧将元素总数 `totalLength = N4 × N3 × N2 × N1` 均分给 `NUM_BLOCKS = 8` 个AICore并行处理；
- 每个核再切分为 `TILE_NUM = 8` 个block，每个block使用 `BUFFER_NUM = 2` 双缓冲；
- **约束：元素总数必须能被 8 × 8 × 2 = 128 整除**（例如 shape `{1, 1, 8, 2048}`，共16384个元素）。

## 2. 适用环境

| 项目 | 要求 |
| --- | --- |
| CANN | 8.5.0 及以上（提供 `npu_op_*` 系列CMake接口） |
| 处理器 | 默认构建目标 **Ascend910B**（Atlas A2系列），其他目标见下方说明 |
| 工具链 | CMake ≥ 3.19，GCC/G++ ≥ 7.5，Python，Make |
| 环境变量 | `source /usr/local/Ascend/cann/set_env.sh`（按实际CANN安装路径调整，新终端需重新执行） |

> **切换构建目标**（如 Ascend310 / Ascend910）需同步修改两处：
> 1. 顶层 `CMakeLists.txt` 中 `ASCEND_SOC_SERIES` 的默认值（或配置时传入 `-DASCEND_SOC_SERIES=xxx`）；
> 2. `op_host/relu.cpp` 中 `AddConfig(...)` 的取值。

## 3. 目录结构

```
Relu
├── CMakeLists.txt          # 顶层构建配置（npu_op_package 算子包声明 + 子目录）
├── build.sh                # 构建入口脚本
├── README.md               # 本说明文档
├── op_host/                # Host侧实现与Tiling文件
│   ├── CMakeLists.txt      # Host侧构建文件（aclnn代码生成、Tiling库）
│   ├── relu.cpp            # 算子原型注册、shape/数据类型推导、Tiling函数
│   └── relu_tiling.h       # Tiling数据结构（Host/Kernel共享）
├── op_kernel/              # Kernel侧实现
│   ├── CMakeLists.txt      # Kernel侧构建文件
│   └── relu.cpp            # 核函数实现（CopyIn→Compute→CopyOut双缓冲流水线）
└── scripts/                # 辅助脚本与测试/验证脚本
    ├── test_relu.cpp       # aclnn单算子调用验证程序（4维float16）
    └── verify.sh           # 一键验证：构建→安装→编译测试程序→运行比对
```

## 4. 编译命令

```bash
cd Relu
source /usr/local/Ascend/cann/set_env.sh   # 尚未加载CANN环境时执行
bash build.sh
```

等价的手动命令：

```bash
cmake -S . -B build
cmake --build build --target binary package --parallel 8
```

构建成功后，产物为 `build` 目录下的 `custom_opp_*.run` 算子安装包。

## 5. 算子安装（部署）

```bash
bash build/custom_opp_*.run
# 安装后算子库与头文件部署到 $ASCEND_OPP_PATH/vendors/customize/ 下：
#   op_api/     单算子API头文件和动态库（aclnn_relu.h、libcust_opapi.so）
#   op_impl/    核函数二进制（.o）和Tiling动态库
#   scripts/    算子包维护脚本
export LD_LIBRARY_PATH=$ASCEND_OPP_PATH/vendors/customize/op_api/lib:$LD_LIBRARY_PATH
```

## 6. 验证方法

### 6.1 一键验证（推荐）

```bash
bash scripts/verify.sh
```

脚本自动完成：构建算子 → 安装 `.run` 算子包 → 编译 `scripts/test_relu.cpp` → 运行验证程序。
程序输出 **`test pass`** 即验证通过。

### 6.2 手动验证

1. 按第4、5节完成构建与安装；
2. 编译验证程序（在工程根目录执行）：

```bash
g++ -std=c++17 scripts/test_relu.cpp -o build/test_relu \
    -I$ASCEND_HOME/include \
    -I$ASCEND_OPP_PATH/vendors/customize/op_api/include \
    -L$ASCEND_HOME/lib64 \
    -L$ASCEND_OPP_PATH/vendors/customize/op_api/lib \
    -lcust_opapi -lnnopbase -lacl_rt \
    -Wl,-rpath,$ASCEND_HOME/lib64 -Wl,-rpath,$ASCEND_OPP_PATH/vendors/customize/op_api/lib
```

3. 运行：

```bash
./build/test_relu
```

验证程序说明：使用4维 shape `{1, 1, 8, 2048}`（16384个元素，可被128整除）、float16、ND格式，
输入取值范围 `[-50, 49]`（同时覆盖负值与非负值），通过 `aclnnRelu` 在NPU上执行，
并将输出与CPU参考值 `max(0, x)` 逐元素比对，全部一致输出 `test pass`。

### 6.3 运行失败排查

若输出 `test failed`、ACL Error 或动态库 `not found` 类错误，请检查：

1. CANN环境变量是否已加载（`source /usr/local/Ascend/cann/set_env.sh`）；
2. 算子包是否已正确安装（`$ASCEND_OPP_PATH/vendors/customize/` 下应有 `op_api`、`op_impl` 目录）；
3. 输入元素总数是否满足可被128整除的约束；
4. Host侧 `AddConfig` 与 CMake 中 `ASCEND_SOC_SERIES` 是否一致。

## 7. 关键实现说明

- **Kernel侧**（`op_kernel/relu.cpp`）：`TPipe`/`TQue` 双缓冲队列，`CopyIn → Compute → CopyOut` 三段式流水线；多核并行通过 `AscendC::GetBlockIdx()`/`AscendC::GetBlockNum()` 实现GM切分；`AscendC::Relu(dst, src, count)` 完成逐元素计算；
- **Host侧**（`op_host/relu.cpp`）：`TilingFunc` 计算元素总数并填充 `ReluTilingData{totalLength, tileNum}`，`SetSimdNumBlocks(8)` 配置核数；`InferShape`/`InferDataType` 保证输出与输入同shape（4维）同类型（float16）；
- **原型注册**：1输入1输出，`DT_FLOAT16` + `FORMAT_ND`，`OP_ADD(Relu)` 完成注册；
- **Tiling传递**：Kernel入口 `relu(...)` 通过 `REGISTER_TILING_DEFAULT(ReluTilingData)` + `GET_TILING_DATA` 反序列化Host侧Tiling参数。
