# add_custom 算子工程

基于 Ascend C 编程语言实现的自定义算子工程。

## 1. 算子功能

对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`：

```
z = x + y
```

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom`（算子类型名 `AddCustom`） |
| 输入 | `x`：2 维张量，float16，ND 格式 |
| 输入 | `y`：2 维张量，float16，ND 格式（Shape 与 `x` 一致） |
| 输出 | `z`：2 维张量，float16，ND 格式（Shape 与 `x` 相同） |
| Shape | 2 维，例如 `[N2, N1]`，支持动态 Shape |
| 执行单元 | AI Core（Vector 计算） |

### Tiling 策略

- 全部 AI Core 参与计算，数据按**连续区间**切分：设总元素数为 `totalSize`、
  核数为 `blockNum`，则 `baseLength = totalSize / blockNum`、
  `extraNum = totalSize % blockNum`，第 `k` 个核处理
  `[k*baseLength + min(k, extraNum), k*baseLength + min(k, extraNum) + baseLength + (k < extraNum ? 1 : 0))` 区间；
- 每个核在自己的区间内按 `tileLength`（8192 个 float16 元素，16KB）分块，
  执行 `CopyIn -> AscendC::Add -> CopyOut` 的向量流水，末块不足 `tileLength` 时按实际长度处理。

## 2. 工程结构

工程根目录仅包含以下六项：

```
add_custom_op/
├── README.md            # 本说明文档
├── build.sh             # 构建入口脚本
├── CMakeLists.txt       # 构建配置（构建 Host 侧 Tiling 共享库）
├── op_host/             # Host 侧实现
│   ├── add_custom.json  # 算子原型定义（opdef）
│   ├── add_custom.tiling# Tiling 数据结构定义
│   ├── add_custom.h     # Host 侧声明（InferShape/ParseTiling/Tiling 类、算子注册）
│   └── add_custom.cpp   # Host 侧实现（Shape 推导、Tiling 解析与计算）
├── op_kernel/           # Kernel 侧实现
│   └── add_custom.cpp   # 核函数实现（CopyIn/Add/CopyOut）
└── scripts/             # 辅助脚本与验证脚本
    ├── gen_opcfg.py     # 由算子原型 JSON 生成 opc 所需的 opcfg.json
    └── test_add_custom.py # Device 端功能验证脚本
```

## 3. 适用环境

| 项目 | 要求 |
| --- | --- |
| 操作系统 | Linux x86_64（昇腾 Atlas 服务器/卡上） |
| CANN | CANN 8.0.RC1 及以上版本（`opc`、`ascend-toolkit`） |
| AI 处理器 | 支持 Ascend C 的昇腾 AI 处理器（如 Ascend 910B 系列 / Atlas A2 系列等，编译时指定具体型号） |
| 编译工具 | gcc（>= 7）、cmake（>= 3.13）、python3（>= 3.7） |
| 验证环境 | PyTorch + torch_npu（与 CANN 版本匹配） |

## 4. 编译命令

### 4.1 加载环境

```bash
# 按 CANN 实际安装路径调整
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

### 4.2 构建

在工程根目录执行：

```bash
bash build.sh
```

`build.sh` 依次完成：

1. 调用 `scripts/gen_opcfg.py` 由 `op_host/add_custom.json` 生成 `scripts/opcfg.json`；
2. 调用 `opc` 编译算子包，产物输出到 `build/output/` 下（包含 Host 侧动态库、
   Tiling 库与 Kernel 二进制）；
3. （可选）通过 `CMakeLists.txt` 构建 Host 侧 Tiling 共享库
   `build/cmake/lib/libadd_custom_tiling.so`，便于 CPU 侧验证 Tiling 逻辑。

清理构建产物：

```bash
bash build.sh clean
```

### 4.3 部署算子包

将 `build/output/` 下的算子产物部署到 CANN 算子库（`vendors/customize` 目录），
或按其提供的安装脚本安装；若采用自定义安装路径，使用算子前需执行对应的
`set_env.bash`，将安装路径追加到环境变量 `ASCEND_CUSTOM_OPP_PATH`。

> 注：若使用 `opc` 编译多型号，需通过 `--soc_version` 指定具体 AI 处理器型号
> （如 `Ascend310P3`、`Ascend910B1` 等），请按实际硬件选择。

## 5. 验证方法

### 5.1 Device 端功能验证

在已部署算子包、且装有昇腾 AI 处理器的服务器上执行：

```bash
# 默认测试 [32, 1024] 与 [2, 8192] 两个 Shape
python3 scripts/test_add_custom.py

# 指定任意 2 维 Shape
python3 scripts/test_add_custom.py --shape 32,1024 --shape 2,8192 --shape 100,37

# 若算子以动态库形式提供，可指定 .so 目录加载
python3 scripts/test_add_custom.py --lib-dir <自定义算子.so目录>
```

脚本会在 NPU 上调用 `torch.ops.add_custom(x, y)`，与 CPU float32 参考值对比
（`torch.allclose`，atol=1e-2、rtol=1e-2），全部用例通过时打印
`result: ALL PASS` 并以退出码 0 结束。

### 5.2 CPU 侧 Tiling 验证（可选）

`CMakeLists.txt` 构建出的 `libadd_custom_tiling.so` 可链接到自写的 C++ 单测，
在无 NPU 环境下检查 Tiling 参数（`totalSize / blockNum / baseLength /
extraNum / tileLength`）是否符合预期。

## 6. 常见问题

| 现象 | 排查建议 |
| --- | --- |
| `opc` 命令不存在 | 未加载 CANN 环境，执行 `source .../set_env.sh` |
| CMake 报找不到 `libop_def_registry.so` | `ASCEND_HOME_PATH` 指向的路径下没有 CANN，检查安装路径 |
| 验证脚本 `torch_npu` 导入失败 | PyTorch 与 torch_npu 版本需与 CANN 版本匹配 |
| 调用 `torch.ops.add_custom` 报未注册 | 算子包未部署成功或 `ASCEND_CUSTOM_OPP_PATH` 未生效 |
