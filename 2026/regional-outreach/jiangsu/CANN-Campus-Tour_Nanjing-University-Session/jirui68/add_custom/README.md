# add_custom 算子

基于 **Ascend C** 编程语言实现的自定义算子工程。算子 `add_custom` 对两个输入张量
`x`、`y` 执行**逐元素加法**，返回结果张量 `z`。

- 数学公式：`z = x + y`
- 输入 / 输出：`x`、`y`、`z` 均为张量
- Shape：2 维，如 `[N2, N1]`（按连续内存切分处理，形状仅需满足两输入一致）
- 数据类型：`float16`
- 数据格式：`ND`（不改变布局，连续存储）

> 命名说明：CANN 约定算子类型（OpType）使用大驼峰 **`AddCustom`**，其对应的
> Kernel 入口函数与源文件名为蛇形 **`add_custom`**。

---

## 一、适用环境

| 项目 | 说明 |
| --- | --- |
| 硬件 | 昇腾 AI 处理器（默认以 A2 / `ascend910b` 为例，可替换为目标设备系列） |
| 软件 | CANN（CANN 9.0 及以上，提供 `npu_op_*` CMake 接口与 Ascend C 编程框架） |
| 操作系统 | Linux（CANN 官方支持的发行版） |
| 工具链 | `g++`（GCC）、`CMake >= 3.19` |
| 运行依赖 | 可用的 NPU 设备（验证阶段使用） |

> 设备系列（SOC）需要三处保持一致：
> 1. `op_host/add_custom.cpp` 中 `AddConfig("<soc>")`
> 2. 顶层 `CMakeLists.txt` 中 `ASCEND_SOC_SERIES`
> 3. `build.sh` 的 `-s <soc>` 参数（或脚本内默认值）
>
> 常用取值如 `ascend910b`（A2）、`ascend310p`（A3），以实际安装的 CANN 支持列表为准。

---

## 二、工程结构

```
add_custom/
├── CMakeLists.txt            # 顶层构建配置：声明算子包、添加子目录
├── build.sh                  # 构建入口脚本
├── README.md                 # 本说明文档
├── op_host/                  # Host 侧实现
│   ├── CMakeLists.txt        #   Host 侧库编译（aclnn / 图原型 / Tiling）
│   ├── add_custom.cpp        #   算子原型注册、Shape/类型推导、Tiling 实现
│   └── add_custom_tiling.h   #   Tiling 数据结构（Host 与 Kernel 共享）
├── op_kernel/                # Kernel 侧实现
│   ├── CMakeLists.txt        #   核函数库编译
│   └── add_custom.cpp        #   核函数实现（z = x + y）
└── scripts/                  # 辅助脚本与测试/验证脚本
    ├── build_and_test.sh     #   一键构建 + 部署 + 验证
    ├── test_add_custom.cpp   #   验证程序（aclnn 单算子调用）
    └── clean.sh              #   清理构建/部署产物
```

---

## 三、实现要点

**Host 侧（`op_host/add_custom.cpp`）**
- 算子原型注册：声明输入 `x`、`y` 与输出 `z`（均 `float16` / `ND`），绑定 Tiling 函数与目标设备。
- `TilingFunc`：读取输入张量元素总数（`N2 * N1`），请求 `NUM_BLOCKS` 个 AI Core，将元素总数写入 Tiling 数据。
- `InferShape` / `InferDataType`：输出与输入 `x` 形状、类型一致（图模式使用）。

**Kernel 侧（`op_kernel/add_custom.cpp`）**
- 将整张量视为连续一维缓冲区，按启动的 AI Core 数量**均匀切分**（最后一个核处理不足部分）。
- 每个核以固定大小 `TILE_LENGTH` 的 tile 在 **GM ↔ UB** 之间搬运数据，并在 UB 上用向量指令 `AscendC::Add` 完成 `z = x + y`，再写回 GM。
- 使用 `REGISTER_TILING_DEFAULT` / `GET_TILING_DATA` 读取 Tiling 数据，`InitSocState` / `PipeBarrier` 完成初始化与收尾。

---

## 四、编译

前置条件：已安装 CANN 并可用（`ASCEND_HOME_PATH` 指向 `ascend-toolkit`），`CMake >= 3.19`。

### 方式一：使用构建入口脚本（推荐）

```bash
cd add_custom
./build.sh                 # 使用默认设备系列（ascend910b）
# 或指定设备系列：
./build.sh -s ascend310p
```

### 方式二：手动调用 CMake

```bash
cd add_custom
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest   # 按实际路径修改
source ${ASCEND_HOME_PATH}/bin/set_env.bash

cmake -S . -B build -DASCEND_SOC_SERIES=ascend910b
cmake --build build --target binary package --parallel 8
```

编译成功后，产物输出在 `build/` 目录，包含一个 `.run` 算子安装包（run 包）。

---

## 五、验证

验证采用 **aclnn 单算子调用** 方式：部署算子包后，在 C/C++ 中调用生成的
`aclnnAddCustomGetWorkspaceSize` / `aclnnAddCustom` 接口，将 `float16` 的 `x`、`y`
上设备执行 `add_custom`，再把结果 `z` 拷回 Host，与参考实现 `x + y` 逐元素比较。

### 方式一：一键构建 + 验证（推荐）

```bash
cd add_custom
bash scripts/build_and_test.sh                # 默认：ascend910b，shape {4, 256}
# 或指定设备系列与形状：
bash scripts/build_and_test.sh ascend910b 32 256
```

输出形如：

```
[PASS] add_custom test passed (shape=32x256, maxDiff=0.000000)
```

### 方式二：手动部署 + 运行验证程序

```bash
cd add_custom
./build.sh                                  # 1. 编译，生成 build/*.run

# 2. 部署 .run 算子包（交互输入部署目录，或使用 --prefix）
bash build/add_custom-*.run

# 3. 设置算子库 / 头文件路径（按实际部署位置调整）
export LD_LIBRARY_PATH=<部署目录>/opp/vendors/customize/op_api/lib:$LD_LIBRARY_PATH

# 4. 编译验证程序（需同时包含 CANN 工具链与算子包的头文件 / 库）
g++ -std=c++17 scripts/test_add_custom.cpp \
    -I${ASCEND_HOME_PATH}/include \
    -I<部署目录>/opp/vendors/customize/op_api/include \
    -L${ASCEND_HOME_PATH}/lib64 \
    -L<部署目录>/opp/vendors/customize/op_api/lib \
    -lcust_opapi -lascendcl -o build/test_add_custom

# 5. 运行（可选参数：n2 n1）
./build/test_add_custom 4 256
```

> 说明：`acl/acl.h`、`aclnn/aclnn_base.h` 来自 CANN 工具链（`${ASCEND_HOME_PATH}/include`），
> `aclnn_add_custom.h` 与 `libcust_opapi.so` 来自算子包部署后的 `op_api` 目录。
> 不同 CANN 版本所需的运行时链接库名可能略有差异（如 `-lascendcl` / `-lacl_rt`），
> 请结合本机 `set_env.bash` 的实际库路径调整。

---

## 六、清理

```bash
cd add_custom
bash scripts/clean.sh     # 删除 build/ 与 deploy/ 等构建/部署产物
```
