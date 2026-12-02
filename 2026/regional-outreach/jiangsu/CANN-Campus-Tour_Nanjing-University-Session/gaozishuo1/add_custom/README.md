# add_custom 算子开发工程

## 一、算子功能

`add_custom` 算子基于 Ascend C 编程语言实现，对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`：

```
z = x + y
```

| 属性 | 说明 |
| ---- | ---- |
| 算子类型 | AddCustom |
| 核函数名 | add_custom |
| 输入 | x：float16，ND 格式；y：float16，ND 格式 |
| 输出 | z：float16，ND 格式，与输入同 shape |
| Shape | 二维，如 [N2, N1] |
| 数据格式 | ND |

## 二、适用环境

| 项目 | 要求 |
| ---- | ---- |
| 硬件 | 集成昇腾 AI 处理器的设备（Atlas 系列），需将工程中 `ascendxxx` 替换为实际型号（如 ascend910b3、ascend310p1） |
| 操作系统 | Linux（Ubuntu / EulerOS 等） |
| 软件依赖 | CANN 8.0 及以上版本（含 Ascend C 算子开发组件、msOpST 测试工具） |
| 编译工具 | CMake ≥ 3.19、GCC ≥ 7.5、Python 3、Make |

编译和运行前需加载 CANN 环境变量：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh   # 按实际安装路径调整
```

## 三、工程目录

```
add_custom
├── build.sh                    # 构建入口脚本
├── CMakeLists.txt              # 顶层构建配置
├── README.md
├── op_host                     # Host 侧实现
│   ├── add_custom.cpp          # 算子原型注册、shape 推导、Tiling 实现
│   ├── add_custom_tiling.h     # Tiling 数据结构定义（Host/Kernel 共用）
│   └── CMakeLists.txt
├── op_kernel                   # Kernel 侧实现
│   ├── add_custom.cpp          # 算子核函数（三级流水：CopyIn/Compute/CopyOut）
│   └── CMakeLists.txt
└── scripts                     # 辅助及验证脚本
    ├── AddCustom_case.json     # msOpST 测试用例定义（shape [8, 2048]，float16）
    └── run_test.sh             # 一键编译、部署并执行 ST 验证
```

## 四、编译命令

### 方式一：使用构建入口脚本

```bash
cd add_custom
./build.sh <soc_version>          # 如 ./build.sh ascend910b3
```

### 方式二：手动执行 CMake

```bash
cd add_custom
cmake -S . -B build_out -DASCEND_SOC_SERIES=<soc_version>
cmake --build build_out --target binary package -j$(nproc)
```

编译成功后，在 `build_out/` 目录下生成自定义算子安装包 `custom_opp_<os>_<arch>.run`。

> 注意：编译前请确认 `CMakeLists.txt` 与 `op_host/add_custom.cpp` 中的处理器型号
> `ascendxxx` 已替换为实际型号，且两处保持一致。

## 五、部署

```bash
./build_out/custom_opp_<os>_<arch>.run
```

安装成功后，算子相关文件部署至 `$ASCEND_OPP_PATH/vendors/customize/` 目录。

## 六、验证方法

### 方式一：msOpST 自动化测试（推荐）

```bash
cd add_custom
./scripts/run_test.sh <soc_version>
```

脚本会依次完成：编译工程 → 部署算子包 → 调用 `msopst` 执行 `scripts/AddCustom_case.json`
中定义的测试用例（shape [8, 2048]，float16，取值范围 [0.1, 1.0]）。
测试通过标准：success count = 1，failed count = 0，详细报告见 `st_out/` 下
`st_report.json`。

也可手动执行：

```bash
msopst run -i scripts/AddCustom_case.json -soc <soc_version> -out st_out
```

### 方式二：aclnn 单算子 API 调用验证

算子部署后，编译生成单算子 API（`aclnnAddCustom`）。可参考 CANN 文档
"自定义算子开发-快速入门"中的调用工程示例：

1. 设置环境变量：
   ```bash
   export LD_LIBRARY_PATH=$ASCEND_OPP_PATH/vendors/customize/op_api/lib/:${LD_LIBRARY_PATH}
   ```
2. 编写调用代码：构造 float16、shape [8, 2048] 的输入 `x`、`y`，依次调用
   `aclnnAddCustomGetWorkspaceSize` 与 `aclnnAddCustom` 执行计算；
3. 将结果拷回 Host 侧，与 `numpy` 计算的 `x + y` 逐元素比对，全部一致即验证通过
   （输出 `test pass`）。

## 七、实现说明与约束

1. **数据类型/格式**：仅支持 float16、ND 格式，shape 为二维 [N2, N1]；
2. **多核与分块**：Kernel 侧采用双缓冲（BUFFER_NUM=2）三级流水；Host 侧 Tiling
   默认 8 核并行、每核 8 个分块，并会根据总数据量自动下调核数，要求
   `N2 * N1` 可被 `核数 × TILE_NUM × BUFFER_NUM`（最大 128）整除，
   建议测试 shape 使用总元素数为 128 整数倍的形式（如 [8, 2048]）；
3. **模型约束**：`x` 与 `y` 的 shape 必须一致。
