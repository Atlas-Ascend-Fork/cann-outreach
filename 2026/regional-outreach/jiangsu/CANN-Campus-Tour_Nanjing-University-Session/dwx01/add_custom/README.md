# add_custom 自定义算子

基于 **Ascend C** 编程语言实现的自定义算子，对两个 2 维 float16 张量执行逐元素加法。

## 1. 算子功能

| 项目 | 说明 |
| --- | --- |
| 算子名称 | add_custom（注册算子类型为 `AddCustom`，核函数名为 `add_custom`） |
| 计算公式 | `z = x + y`（逐元素加法） |
| 输入 x | 2 维张量，shape `[N2, N1]`，float16，ND 格式 |
| 输入 y | 2 维张量，shape `[N2, N1]`，float16，ND 格式 |
| 输出 z | 与输入同 shape、同数据类型、同格式 |
| 执行单元 | 昇腾 AI 处理器（AI Core 矢量单元，SIMD） |

> 命名说明：CANN 要求算子类型（OpType）采用大驼峰命名（`AddCustom`），
> 对应的核函数名与实现文件名按 CANN 规则转换为下划线命名（`add_custom`），
> 两者是同一算子的注册名与实现名。

## 2. 工程结构

```
add_custom
├── build.sh                    # 构建入口脚本（编译 + 打包 + 安装）
├── CMakeLists.txt              # 构建配置（算子包声明、CANN ASC 模块加载）
├── README.md                   # 本文档
├── op_host                     # Host 侧实现
│   ├── CMakeLists.txt          # Host 侧构建配置（代码生成 + Tiling 库 + aclnn 库）
│   ├── add_custom_tiling.h     # Tiling 数据结构定义（Host/Kernel 共享）
│   └── add_custom.cpp          # Tiling 计算、Shape/DataType 推导、算子原型注册
├── op_kernel                   # Kernel 侧实现
│   ├── CMakeLists.txt          # Kernel 侧构建配置（Ascend C 核函数编译）
│   └── add_custom.cpp          # Ascend C 核函数（双缓冲流水 + 矢量加法）
└── scripts                     # 辅助脚本与测试 / 验证脚本
    ├── test_add_custom.cpp     # ACL 单算子接口端到端测试程序
    ├── run_test.sh             # 测试编译 + 运行脚本
    └── verify.py               # 辅助验证（部署检查 / CPU 参考 / 端到端）
```

| 文件 | 说明 |
| --- | --- |
| `build.sh` | 构建入口：环境检查 → CMake 配置 → 编译打包 → 安装 `.run` 包 |
| `CMakeLists.txt` | 顶层构建配置：声明算子包（`npu_op_package`）、加载 CANN ASC 模块、添加子目录 |
| `op_host/add_custom.cpp` | Host 侧：`TilingFunc`（Tiling 计算）、`InferShape`/`InferDataType`（图模式推导）、`OpDef` 算子原型注册（`OP_ADD`） |
| `op_host/add_custom_tiling.h` | Tiling 数据结构 `AddCustomTilingData{totalLength, tileNum}`，Host 与 Kernel 共享 |
| `op_kernel/add_custom.cpp` | Kernel 侧：`KernelAdd` 模板类（双缓冲流水）+ 核函数入口 `add_custom`（`__aicore__`） |
| `scripts/*` | 测试与验证脚本（见第 6 节） |

## 3. 适用环境

| 项目 | 要求 |
| --- | --- |
| 硬件 | 昇腾 AI 处理器（默认构建目标 `ascend910b`，可按第 5.4 节更换） |
| 操作系统 | Linux（x86_64 / aarch64） |
| CANN | 提供 `npu_op_*` CMake 接口的 CANN 版本（CANN 8.5.0 及以上 / 社区版 9.x），且已安装 |
| 构建工具 | cmake ≥ 3.19、g++（支持 C++17） |
| 环境变量 | 已加载 CANN 环境：`source <CANN 安装路径>/set_env.sh` |
| 运行时依赖 | 验证脚本需要 g++；`verify.py --cpu-ref` 需要 Python3 + numpy（可选） |

## 4. Tiling 设计与 Shape 约束

- Host 侧 Tiling 固定启动 `NUM_BLOCKS = 8` 个 AI Core；
- 每个 Core 处理 `totalLength / 8` 个元素，Kernel 侧按 `TILE_NUM = 8` 分块、双缓冲（`BUFFER_NUM = 2`）流水；
- 每块处理 `STATIC_TILE_LENGTH = 128` 个元素；
- 因此输入张量总元素个数必须满足：

  ```
  totalLength = NUM_BLOCKS × TILE_NUM × BUFFER_NUM × STATIC_TILE_LENGTH
              = 8 × 8 × 2 × 128 = 16384
  ```

  即 `N2 × N1 = 16384`，例如 `[8, 2048]`、`[64, 256]`、`[16, 1024]`。
- Kernel 侧通过断言校验该约束（`runtimeTileLength == STATIC_TILE_LENGTH`），不满足时核函数报错；
- 如需支持其他数据规模，需**同步**修改 `op_host/add_custom.cpp` 中的 `NUM_BLOCKS`/`TILE_NUM` 与 `op_kernel/add_custom.cpp` 中的 `STATIC_TILE_LENGTH` 并保持上式成立，然后重新编译。

## 5. 编译

### 5.1 前置准备

```bash
# 加载 CANN 环境（路径按实际安装位置调整）
source /usr/local/Ascend/cann/set_env.sh
```

### 5.2 一键构建（推荐）

```bash
cd add_custom

# 编译 + 打包 + 安装
./build.sh

# 仅编译 + 打包（不安装）
BUILD_ONLY=1 ./build.sh
```

构建成功后，`build/` 目录下生成 `.run` 格式算子安装包，并自动安装部署。

### 5.3 手动构建

```bash
cd add_custom

# 1. CMake 配置
cmake -S . -B build -DASCEND_SOC_SERIES=ascend910b

# 2. 编译 + 打包
cmake --build build --target binary package --parallel 8

# 3. 安装算子包
./build/custom_opp_*.run
```

### 5.4 更换构建目标（AI 处理器系列）

需同时修改两处，保持一致：

1. 构建参数：`-DASCEND_SOC_SERIES=<系列>`（或 `ASCEND_SOC_SERIES=<系列> ./build.sh`）；
2. `op_host/add_custom.cpp` 中 `this->AICore().AddConfig("<系列>")`。

### 5.5 部署结果

安装完成后，算子文件位于 `$ASCEND_OPP_PATH/vendors/customize/` 下：

```
customize
├── op_api        # 单算子 API 头文件与动态库（aclnn_add_custom.h、libcust_opapi.so）
├── op_impl       # 核函数二进制（.o）与 Tiling 动态库（libcust_optiling.so）
├── scripts       # 算子包维护脚本
└── version.info  # 版本信息
```

## 6. 验证

测试 / 验证脚本统一位于 `scripts/` 目录：

| 脚本 | 说明 | 是否需要 NPU |
| --- | --- | --- |
| `scripts/test_add_custom.cpp` | ACL 单算子接口端到端测试程序（源码） | 是 |
| `scripts/run_test.sh` | 一键编译 + 运行 `test_add_custom.cpp` | 是 |
| `scripts/verify.py` | 部署检查 / CPU 参考生成 / 端到端运行 | 可选 |

### 6.1 一键验证（推荐）

```bash
# 加载 CANN 环境（若尚未加载）
source /usr/local/Ascend/cann/set_env.sh

# 方式一：直接运行 C++ 端到端测试
bash scripts/run_test.sh

# 方式二：Python 辅助验证（部署检查 + CPU 参考 + 端到端）
python3 scripts/verify.py --check-deploy --cpu-ref --run
```

### 6.2 手动编译并运行测试

```bash
source /usr/local/Ascend/cann/set_env.sh
CANN=/usr/local/Ascend/cann   # 按实际 CANN 安装路径调整

g++ -std=c++17 -o /tmp/test_add_custom scripts/test_add_custom.cpp \
    -I${CANN}/include \
    -I${CANN}/opp/vendors/customize/op_api/include \
    -L${CANN}/lib64 \
    -L${CANN}/opp/vendors/customize/op_api/lib \
    -lacl_rt -lacl_op_compiler -lcust_opapi -lpthread \
    -Wl,-rpath,${CANN}/lib64 \
    -Wl,-rpath,${CANN}/opp/vendors/customize/op_api/lib

/tmp/test_add_custom 0     # 参数为 deviceId
```

### 6.3 验证原理与成功标志

- 测试生成 shape `[8, 2048]`（总元素 16384，满足第 4 节 Tiling 约束）的 2 维 float16 整数输入 `x`、`y`；
- 通过 `aclCreateTensor` 构造 ND 格式张量，调用 `aclnnAddCustomGetWorkspaceSize` / `aclnnAddCustom` 两段式接口在 NPU 上执行；
- 结果拷回 Host 后与 CPU 参考 `z = x + y` **逐元素精确比对**（输入取整数值，float16 加法结果精确，无舍入误差）。

验证成功时输出：

```
shape = [8, 2048], dtype = float16, format = ND, count = 16384
test pass
```

### 6.4 性能剖析（可选）

```bash
msprof --output=/tmp/add_custom_prof /tmp/test_add_custom 0
```

## 7. 常见问题

| 现象 | 可能原因与处理 |
| --- | --- |
| `find_package(ASC)` 失败 | 未加载 CANN 环境，执行 `source set_env.sh`；或 CANN 版本过旧（需支持 `npu_op_*` 接口） |
| build 目录下无 `.run` 文件 | 检查 `package` 步骤的 CMake 错误日志；确认 CANN 版本与 `ASCEND_SOC_SERIES` 匹配 |
| 运行时 `libcust_opapi.so: cannot open` | 算子未部署或 `LD_LIBRARY_PATH` 缺少 `$ASCEND_OPP_PATH/vendors/customize/op_api/lib` |
| 核函数断言 `runtime tileLength must match template tileLength` | 输入总元素数不满足 16384 约束，见第 4 节 |
| Tiling 报错 / 算子未找到 | 构建目标与运行芯片不一致，按第 5.4 节同步修改后重新编译部署 |
