# add_custom 自定义算子（Ascend C）

对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`：**z = x + y**

| 项 | 规格 |
|----|------|
| 算子名称 | `add_custom` |
| 输入 | `x`、`y` —— `float16`，`ND` 格式，2 维 `[N2, N1]` |
| 输出 | `z` —— `float16`，`ND` 格式，与 `x` 同形状 |
| 编程框架 | Ascend C（向量编程范式：TPipe + TQue 双缓冲流水线） |
| 并行策略 | 多核并行（`NUM_BLOCKS = 8` 个 AI 向量核）+ 单核双缓冲流水（`BUFFER_NUM = 2`） |

## 工程结构

```
AddCustom
├── CMakeLists.txt            // 工程顶层 CMake（声明算子包）
├── build.sh                  // 一键构建脚本
├── op_host                   // Host 侧实现
│   ├── add_custom.cpp        // 算子原型注册（OpDef）+ Shape/DataType 推导 + Tiling
│   └── CMakeLists.txt        // 生成 aclnn 调用代码并编译 Host 侧库
├── op_kernel                 // 核函数（Kernel）侧实现
│   ├── add_custom.cpp        // 算子核函数（TPipe 向量流水线）
│   ├── add_custom_tiling.h   // 共享 TilingData 结构体（Host/Kernel 共同引用）
│   └── CMakeLists.txt        // 编译 Kernel 库并打包
└── AddCustomTest             // aclnn 单算子 API 调用验证工程
    ├── main.cpp              // 端到端验证：准备数据 → 调用算子 → 校验结果
    └── CMakeLists.txt
```

## 开发环境要求

| 工具 | 版本要求 | 说明 |
|------|----------|------|
| CANN | 8.0.RC2 及以上（示例按 9.0 文档编写） | 昇腾 AI 处理器软件包 |
| CMake | ≥ 3.19 | 构建系统 |
| GCC / G++ | ≥ 7.5 | C++ 编译器 |
| Python | 与所用 CANN 版本一致 | 代码生成及算子编译依赖 |
| 硬件 | 昇腾 NPU（示例默认 ascend910b） | 编译与运行 |

## 数据规模约束

Kernel 侧对数据做 `核数 × 分块数 × 双缓冲数` 的整除切分，调用时需满足：

```
totalLength（= N2 × N1）能被 NUM_BLOCKS × TILE_NUM × BUFFER_NUM = 8 × 8 × 2 = 128 整除
```

即 `[N2, N1]` 的元素总数须为 128 的倍数（如 `[8, 2048]`、`[4, 1024]` 等）。
若需调整规模，同步修改 `op_host/add_custom.cpp` 中的 `NUM_BLOCKS`、`TILE_NUM`
与 `op_kernel/add_custom.cpp` 中的 `BUFFER_NUM` 并保持整除关系即可。

## 构建步骤（Linux + CANN 环境）

```bash
# 1. 加载 CANN 环境变量（每次新终端执行）
source /usr/local/Ascend/cann/set_env.sh

cd AddCustom

# 2. 构建（第二个参数为 AI 处理器系列，需与 op_host/add_custom.cpp 中 AddConfig 一致）
./build.sh ascend910b
# 等价于：
# cmake -S . -B build -DASCEND_SOC_SERIES=ascend910b
# cmake --build build --target binary package --parallel 8
```

构建成功后产物在 `build/` 目录下，包含 `.run` 格式的算子安装包。

## 部署

```bash
./build/custom_opp_*.run
```

安装完成后算子库部署到 `$ASCEND_OPP_PATH/vendors/customize/` 下：

```
customize
├── op_api        // 单算子 API 头文件和动态库（aclnn_add_custom.h、libcust_opapi.so）
├── op_impl       // 核函数二进制（.o）和 Tiling 动态库
├── scripts       // 算子包维护脚本
└── version.info  // 版本信息
```

设置单算子 API 库路径：

```bash
export LD_LIBRARY_PATH=/usr/local/Ascend/cann/opp/vendors/customize/op_api/lib/:${LD_LIBRARY_PATH}
```

## 验证

```bash
cd AddCustom/AddCustomTest
mkdir -p build && cd build
cmake ../ -DCMAKE_SKIP_RPATH=TRUE
make
cd ..
./output/execute_add_op
```

输出 `test pass` 表示端到端验证通过（验证形状为 2 维 `[8, 2048]`，float16，ND）。

## 常见问题

| 现象 | 排查 |
|------|------|
| `ACL Error` | CANN 环境变量未加载（`source set_env.sh`）；算子未部署 |
| 动态库 `not found` | `LD_LIBRARY_PATH` 未包含 `op_api/lib` |
| 编译报找不到 `ASC` 包 | 未加载 CANN 环境变量，或 CMake 版本 < 3.19 |
| 非 128 倍数形状报错 | 调整形状或 `NUM_BLOCKS`/`TILE_NUM`/`BUFFER_NUM`，见"数据规模约束" |

## 参考

- CANN《Ascend C 算子工程化开发快速入门》（以 AddCustom 为例，与本算子一致）
- CANN《Ascend C 编程指南》——向量编程范式（TPipe/TQue）、核函数实现、Host 侧 Tiling
- 使用 msOpGen 工具可生成等价工程骨架：`msOpGen` 快速入门文档
