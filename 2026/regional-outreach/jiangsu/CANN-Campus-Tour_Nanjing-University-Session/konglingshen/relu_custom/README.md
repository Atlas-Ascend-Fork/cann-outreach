# ReluCustom —— Ascend C ReLU 算子（FP16 / 4D ND）

基于 Ascend C 框架（CANN 8.x）开发的 ReLU 自定义算子，采用官方**简易自定义算子工程**
（单算子 API / aclnn 调用）流程。

## 算子描述

| 项目 | 说明 |
| --- | --- |
| 输入 | `x`：float16（DT_FLOAT16），ND 格式，4 维 shape `[N4, N3, N2, N1]` |
| 输出 | `y`：与输入同 dtype、同 format、同 shape |
| 计算 | `y[i] = max(0, x[i])`，逐元素 |
| 编程范式 | TPipe-TQue 三段式流水线（CopyIn/Compute/CopyOut），BUFFER_NUM=2 双缓冲 |

## 目录结构

```
ReluCustom/                          # 本目录：完整代码（源码工程）
├── relu_custom.json                 # 算子原型定义（msopgen 生成工程用）
├── op_host/
│   └── relu_custom.cpp              # 【完整代码】Host 侧：算子原型注册 + Tiling 实现
├── op_kernel/
│   ├── relu_custom.cpp              # 【完整代码】Kernel 侧：Ascend C 核函数
│   └── relu_custom_tiling.h         # 【完整代码】TilingData 结构定义（host/kernel 共用）
├── cmake/
│   └── config.cmake                 # 【完整代码】编译配置参考（覆盖生成工程中的同名文件）
├── test/
│   ├── test_aclnn_relu.cpp          # 【完整代码】aclnn 单算子 API 调用 + 精度校验
│   └── build_and_run_test.sh        # 测试编译与运行脚本
├── one_key_build.sh                 # 一键构建脚本（推荐）
└── ReluCustom_build/                # 构建产物目录（one_key_build.sh 自动生成，勿手改）
    ├── build.sh / CMakeLists.txt / cmake/util ...   # msopgen 生成的脚手架（勿手写）
    └── build_out/op_api/            # 编译产物
        ├── include/aclnn_relu_custom.h
        └── lib/libcust_opapi.so
```

> `ReluCustom_build/` 内的 `build.sh`、`CMakeLists.txt`、`cmake/func.cmake`、`cmake/util/` 等
> 由官方工具 **msopgen** 自动生成（官方明确不建议手写这些内部 cmake 脚本，以免与 CANN
> 版本不匹配）。开发者唯一需要编辑的 CMake 文件是 `cmake/config.cmake`（已提供）。

## 环境要求

- 已安装 CANN 8.x（ascend-toolkit），并执行 `source $ASCEND_HOME_PATH/set_env.sh`
- 有昇腾 AI 处理器（`npu-smi info` 确认型号，如 `Ascend910B`）
- 已安装 g++（C++17）

## 编译命令（推荐：一键构建）

```bash
cd ReluCustom
bash one_key_build.sh              # 默认型号 ascend910b
# 或其他型号，例如：
bash one_key_build.sh ascend310p3
```

脚本自动完成：`msopgen gen` 生成工程脚手架 → 覆盖本项目完整代码 → 替换型号 → `./build.sh` 编译。
成功后产物：

```
ReluCustom_build/build_out/op_api/include/aclnn_relu_custom.h   # aclnn 接口头（自动生成）
ReluCustom_build/build_out/op_api/lib/libcust_opapi.so          # 算子动态库（tiling + kernel）
```

## 手动编译流程（了解细节 / 一键脚本不适用时）

### 第 1 步：环境准备

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
# 如 CANN 安装在其他路径，请替换为实际路径
```

### 第 2 步：用 msopgen 生成算子工程脚手架

```bash
$ASCEND_HOME_PATH/python/site-packages/bin/msopgen gen \
    -i <path-to>/ReluCustom/relu_custom.json \
    -c ai_core-ascend910b \
    -lan cpp \
    -out <path-to>/ReluCustom/ReluCustom_build \
    -f aclnn
```

参数说明：

| 参数 | 说明 |
| --- | --- |
| `-i` | 算子原型定义 json（本目录下的 `relu_custom.json`） |
| `-c` | `ai_core-<型号>`，型号来自 `npu-smi info` 的 Name（如 `ascend910b`、`ascend310p3`） |
| `-lan` | `cpp` 表示基于 Ascend C 编程框架 |
| `-out` | 生成目录（**不要用本源码目录**，否则会覆盖我们的完整代码） |
| `-f aclnn` | 生成**简易自定义算子工程**（仅支持 aclnn 单算子 API 调用） |

### 第 3 步：覆盖完整代码文件

```bash
B=<path-to>/ReluCustom/ReluCustom_build
cp -f <path-to>/ReluCustom/op_host/relu_custom.cpp       $B/op_host/relu_custom.cpp
cp -f <path-to>/ReluCustom/op_kernel/relu_custom.cpp     $B/op_kernel/relu_custom.cpp
cp -f <path-to>/ReluCustom/op_kernel/relu_custom_tiling.h $B/op_kernel/relu_custom_tiling.h
cp -f <path-to>/ReluCustom/cmake/config.cmake            $B/cmake/config.cmake
# 生成目录下若存在 op_host/relu_custom_tiling.h（宏定义模板），可删除，本工程不再使用
```

### 第 4 步：配置 CMake

`cmake/config.cmake` 中确认两个值（与第 2 步型号一致）：

```cmake
set(ASCEND_CANN_PACKAGE_PATH /usr/local/Ascend/cann CACHE PATH "")  # CANN 实际安装路径
set(ASCEND_COMPUTE_UNIT ascend910b CACHE STRING "")
```

### 第 5 步：编译

```bash
cd $B
./build.sh
```

## 运行测试

```bash
cd ReluCustom
bash test/build_and_run_test.sh
# 若手动构建到了别的目录： bash test/build_and_run_test.sh <build_dir>
```

或手动执行（`CANN_PATH` 为 CANN 安装路径，`BUILD_OUT` 为 build_out 目录）：

```bash
g++ -std=c++17 test/test_aclnn_relu.cpp -o test/test_aclnn_relu \
    -I${CANN_PATH}/include \
    -I${CANN_PATH}/include/aclnn \
    -I${BUILD_OUT}/op_api/include \
    -L${CANN_PATH}/lib64 \
    -L${BUILD_OUT}/op_api/lib \
    -lacl -laclop -lcust_opapi -lpthread

LD_LIBRARY_PATH=${CANN_PATH}/lib64:${BUILD_OUT}/op_api/lib:$LD_LIBRARY_PATH \
    ./test/test_aclnn_relu
```

预期输出：两个 shape 用例均 `PASS`，最后打印 `=== ALL TESTS PASSED ===`。
（用例1 shape `[2,3,7,11]` 共 462 元素、不能被核数整除，专门验证尾数处理；
用例2 shape `[1,16,64,64]` 共 65536 元素，验证多核流水。）

## Tiling 策略说明

| TilingData 字段 | 含义 |
| --- | --- |
| `totalLength` | 4 维 shape 各维乘积（总元素个数） |
| `blockLength` | `ceil(totalLength / coreNum)`，每核处理一段；末核处理尾数 |
| `tileLength` | 单核内每 tile 1024 个元素（2KB），双缓冲 in/out 共 8KB，保证 UB 放得下 |

- 核函数内按 `GetBlockIdx()` 计算本核 GM 起始地址与长度，任意 4 维 shape
  （含不能被核数整除的）均正确；
- `blockDim` 默认 `BLOCK_DIM = 8`（`op_host/relu_custom.cpp`），保证任意平台正确运行；
  追求性能可改为平台 AIV 核数（文件内已给出 `platform_ascendc::PlatformAscendC` 的注释示例）。

## 版本适配注意

1. **型号不是 ascend910b 时**，以下三处保持一致（一键脚本会自动处理）：
   - `msopgen gen -c ai_core-<型号>`
   - `op_host/relu_custom.cpp` 中 `AddConfig("<型号>")`
   - `cmake/config.cmake` 的 `ASCEND_COMPUTE_UNIT`
2. 测试代码中 `aclnnReluCustom*` 的调用签名以实际生成的
   `build_out/op_api/include/aclnn_relu_custom.h` 为准（不同 CANN 小版本签名可能略有差异，
   如新增 exec 参数）。
3. 较新 CANN（9.x / devkit）中，队列位置枚举可能改名为 `TPosition::VECIN`
   （本代码按 8.x 的 `QuePosition::VECIN` 编写），核函数入口参数也可能写作
   `__gm__ uint8_t*`，按所装版本头文件微调即可，流水线逻辑不变。
