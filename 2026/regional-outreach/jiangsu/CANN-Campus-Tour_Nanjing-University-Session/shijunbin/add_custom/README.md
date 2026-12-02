# add_custom 算子

基于 Ascend C 编程语言实现的自定义算子，对两个输入张量执行逐元素加法。

## 一、算子功能

对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`，数学公式为：

```
z = x + y
```

- 算子名称：`add_custom`（算子类型 `AddCustom`）
- 输入：`x`、`y`，shape 为 2 维 `[N2, N1]`，数据类型 `float16`，数据格式 `ND`
- 输出：`z`，shape 与输入相同 `[N2, N1]`，数据类型 `float16`，数据格式 `ND`

## 二、工程结构

```
add_custom
├── build.sh                       # 编译入口脚本
├── CMakeLists.txt                 # 工程构建配置
├── README.md                      # 本说明文件
├── op_host                        # Host侧实现
│   ├── add_custom.cpp             # 算子原型注册、Shape推导、Tiling实现
│   ├── add_custom_tiling.h        # Tiling数据结构定义（Host/Kernel共用）
│   └── CMakeLists.txt             # Host侧编译配置
├── op_kernel                      # Kernel侧实现
│   ├── add_custom.cpp             # 算子核函数实现
│   └── CMakeLists.txt             # Kernel侧编译配置
└── scripts                        # 测试与验证脚本
    ├── AddCustom_case.json        # msOpST算子测试用例定义文件
    └── run_st_test.sh             # msOpST验证执行脚本
```

## 三、适用环境

| 项目 | 要求 |
| --- | --- |
| 硬件 | 昇腾 AI 处理器（默认构建目标 `ascend910b`，可按环境替换为 `ascend310p` 等） |
| CANN | CANN 8.0.RC2 及以上版本（提供 `npu_op_*` 系列 CMake modules） |
| 操作系统 | Linux（x86_64 或 aarch64） |
| CMake | ≥ 3.19 |
| GCC/G++ | ≥ 7.5，支持 C++17 |
| Python | 与所用 CANN 版本的环境要求一致 |

> 注意：构建目标 `ASCEND_SOC_SERIES`（见根目录 CMakeLists.txt）必须与
> `op_host/add_custom.cpp` 中 `AICore().AddConfig(...)` 注册的处理器型号保持一致。
> 更换环境时请同时修改这两处。

## 四、编译命令

```bash
# 1. 加载CANN环境变量（按实际安装路径修改）
source /usr/local/Ascend/cann/set_env.sh

# 2. 编译（在算子工程根目录执行）
./build.sh
# 或指定CANN路径与构建目标：
# ./build.sh /usr/local/Ascend/cann ascend910b
```

编译成功后，在 `build/` 目录下生成自定义算子安装包 `custom_opp_<os>_<arch>.run`。

## 五、部署

在算子工程根目录执行，将算子包安装到算子库：

```bash
./build/custom_opp_*.run
```

安装后算子部署至 `$ASCEND_OPP_PATH/vendors/customize/` 目录。安装完成后重新加载CANN环境变量：

```bash
source /usr/local/Ascend/cann/set_env.sh
```

## 六、验证方法

本工程提供基于 CANN ST 测试工具 `msOpST` 的验证方式，脚本位于 `scripts/` 目录。

### 1. 测试用例说明

`scripts/AddCustom_case.json` 定义了一个测试用例：

- 用例名：`Test_AddCustom_001`
- 输入 `x`、`y`：shape `[8, 2048]`，float16，ND，取值范围 [0.1, 1.0] 均匀分布
- 输出 `z`：shape `[8, 2048]`，float16，ND

### 2. 执行验证

```bash
# 配置环境变量（${INSTALL_DIR}为CANN安装目录，如 /usr/local/Ascend/cann）
export DDK_PATH=${INSTALL_DIR}
export NPU_HOST_LIB=${INSTALL_DIR}/x86_64-linux/devlib

# 执行ST测试
cd scripts
./run_st_test.sh <soc_version>
# 例如：./run_st_test.sh Ascend910B3
```

### 3. 结果判定

验证通过时输出类似：

```
- test case count: 1
- success count: 1
- failed count: 0
```

并生成 `st_report.json` 测试报告；`success count` 为 1 即算子功能验证通过（结果与
`x + y` 期望值一致）。

## 七、注意事项

1. 交付目录不包含任何 Git 元数据、缓存或编译产物；编译产物仅生成于 `build/` 目录。
2. 如需更换AI处理器型号，请同步修改：
   - 根目录 `CMakeLists.txt` 中 `ASCEND_SOC_SERIES`（或编译时传入 `-DASCEND_SOC_SERIES=<soc>`）；
   - `op_host/add_custom.cpp` 中 `AICore().AddConfig(...)`；
   - `scripts/run_st_test.sh` 中的 `<soc_version>` 参数。
3. 本算子支持任意 2 维 `[N2, N1]` float16 输入，Tiling 自动按数据总量切分。
