# AddCustom —— Ascend C 自定义逐元素加法算子

实现 `z = x + y`（逐元素加法）：

| 项目 | 说明 |
|---|---|
| 输入 | `x`、`y`：2 维张量 `[N2, N1]`，`float16`，`Format = ND`，shape 一致 |
| 输出 | `z`：2 维张量 `[N2, N1]`，`float16`，`Format = ND`，shape 与输入一致 |
| 计算 | Vector 单元逐元素加法 `z[i] = x[i] + y[i]` |
| 数据切分 | 两级切分：多核切分（`NUM_BLOCKS` 个 AI Core）+ 核内分块（`TILE_NUM` 块，`BUFFER_NUM=2` 双缓冲流水） |

## 工程结构

```
AddCustom
├── CMakeLists.txt              # 工程 CMakeLists：声明算子包，选择构建目标
├── op_host                     # Host 侧
│   ├── add_custom.cpp          #   算子原型注册（OpDef）、InferShape/InferDataType、Tiling 函数
│   └── CMakeLists.txt          #   代码生成 + 编译 Host 侧库（cust_opapi / cust_optiling）
├── op_kernel                   # 核函数（Kernel）侧
│   ├── add_custom.cpp          #   算子计算实现（双缓冲流水 + SetFlag/WaitFlag 同步）
│   ├── add_custom_tiling.h     #   共享 Tiling 数据结构（Host 与 Kernel 共同引用）
│   └── CMakeLists.txt          #   编译核函数库并打包
└── test                        # aclnn 单算子调用验证工程
    ├── main.cpp                #   编译运行后输出 "test pass" 表示验证通过
    └── CMakeLists.txt
```

> 说明：本工程采用 CANN 新版自定义算子工程结构（CMake `npu_op_*` 接口 + C++ `OpDef` 注册），
> 因此**没有 JSON 算子定义文件**——算子原型由 `op_host/add_custom.cpp` 中的
> `AddCustom : public OpDef` 类注册定义。

## 前置环境

- Linux + CANN 已安装，且当前终端已加载环境变量：

  ```bash
  source /usr/local/Ascend/cann/set_env.sh
  ```

- 工具链：CMake ≥ 3.19、GCC/G++ ≥ 7.5、Python、Make。

## ⚠️ 数据规模约束（重要）

Kernel 侧断言要求数据量与分块参数严格配套：

```
totalLength = NUM_BLOCKS × TILE_NUM × BUFFER_NUM × STATIC_TILE_LENGTH
            = 8 × 8 × 2 × 128
            = 16384 个元素
```

即调用算子的 2 维 shape `[N2, N1]` 必须满足 `N2 × N1 = 16384`，
例如 `[8, 2048]`、`[4, 4096]`、`[16, 1024]`、`[2, 8192]` 等。

如需支持其他数据规模，请**同步**修改以下三处并保持上述等式成立：

| 参数 | 位置 | 默认值 |
|---|---|---|
| `NUM_BLOCKS`（启动核数） | `op_host/add_custom.cpp` `TilingFunc` | 8 |
| `TILE_NUM`（核内分块数） | `op_host/add_custom.cpp` `TilingFunc` | 8 |
| `BUFFER_NUM`（双缓冲数） | `op_kernel/add_custom.cpp` | 2 |
| `STATIC_TILE_LENGTH`（编译期分块长度） | `op_kernel/add_custom.cpp` 模板参数 | 128 |

## 编译

### 第 0 步：替换构建目标占位符

`ascendxxx` 为占位符，**必须**替换为你实际的 AI 处理器系列
（如 `Ascend910B`），两处需保持一致：

1. `CMakeLists.txt` 中的 `ASCEND_SOC_SERIES "ascendxxx"`
2. `op_host/add_custom.cpp` 中的 `AddConfig("ascendxxx")`

### 第 1 步：编译算子包

```bash
cd AddCustom
cmake -S . -B build
cmake --build build --target binary package --parallel 8
```

成功后 `build/` 目录生成 `custom_opp_*.run` 算子安装包。

### 第 2 步：部署算子包

```bash
./build/custom_opp_*.run
```

安装后算子库与头文件部署到 `$ASCEND_OPP_PATH/vendors/customize/`：

```
customize
├── op_api        # aclnn_add_custom.h、libcust_opapi.so（单算子 API）
├── op_impl       # 核函数二进制（.o）和 Tiling 动态库
├── scripts
└── version.info
```

设置单算子 API 库路径：

```bash
export LD_LIBRARY_PATH=/usr/local/Ascend/cann/opp/vendors/customize/op_api/lib/:${LD_LIBRARY_PATH}
```

### 第 3 步：编译并运行测试

```bash
cd test
mkdir -p build && cd build
cmake ../ -DCMAKE_SKIP_RPATH=TRUE
make
cd ..
./output/execute_add_op
```

输出 `test pass` 表示端到端验证通过。

## 测试失败排查

- `test failed`：检查 kernel 计算逻辑与分块参数配套关系。
- `ACL Error`：检查 CANN 环境变量是否加载、算子是否已部署。
- `not found`（动态库）：检查 `LD_LIBRARY_PATH` 是否包含
  `vendors/customize/op_api/lib`。
- 核函数启动断言失败（`runtime tileLength must match template tileLength`）：
  说明传入 shape 的总元素数不满足上文的数据规模约束，按说明调整 shape 或分块参数。
