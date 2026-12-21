# add_custom 自定义算子工程

基于 Ascend C 实现的逐元素加法自定义算子，用于 CANN 自定义算子开发流程示例。

## 1. 算子功能

- **数学公式**：`z = x + y`（逐元素加法）
- **输入**：
  - `x`：2 维张量，shape 形如 `[N2, N1]`
  - `y`：2 维张量，shape 与 `x` 完全一致
- **输出**：`z`：与 `x`/`y` 同 shape、同数据类型
- **数据类型**：`float16`（输入输出一致）
- **数据格式**：`ND`（连续内存布局，无维度间隔）
- **Shape 约束**：`x`、`y` 必须均为 2 维且各维大小相等，否则 tiling/shape
  推导阶段报错（`GRAPH_FAILED`）。

Host 侧（`op_host/add_custom.cpp`）负责 tiling 计算（元素总数、单核处理量、
迭代次数、核数分配）与 shape/数据类型推导；Kernel 侧（`op_kernel/add_custom.cpp`）
通过 `TPipe`/`TQue` 双缓冲流水线执行 GM→UB 加载、向量 `Add` 计算与 UB→GM 写回。

## 2. 适用环境

| 项目 | 要求 |
| --- | --- |
| 操作系统 | Ubuntu 20.04 / openEuler 等 Linux x86_64 主机 |
| CANN 工具套件 | 已安装 Ascend toolkit（含 Ascend C 编译器 `ccec`） |
| 环境变量 | `ASCEND_TOOLKIT_HOME` 必需；`ASCEND_TOOLKIT_TOOLCHAIN` 可选（默认取 `$ASCEND_TOOLKIT_HOME/toolchain`） |
| 构建工具 | cmake >= 3.16、g++（支持 C++17）、bash |
| 验证脚本依赖 | python3 + numpy（仅测试数据脚本需要） |
| 目标芯片 | 昇腾 AI 处理器（Ascend310B 等，可按需修改 CMakeLists 中 `--npu-support-arch`） |

环境准备示例：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh   # 按实际安装路径调整
./scripts/check_env.sh                              # 构建前自检
```

## 3. 目录结构

```
add_custom/
├── op_host/
│   └── add_custom.cpp        # Host 侧：TilingData 定义、TilingFunc、InferShape
├── op_kernel/
│   └── add_custom.cpp        # Kernel 侧：__aicore__ 入口与逐元素加法实现
├── scripts/
│   ├── check_env.sh          # 构建环境自检
│   ├── gen_data.py            # 测试数据生成 / 精度比对（numpy）
│   ├── precision_check.cpp   # 精度比对辅助程序（x86 可编译运行）
│   └── run_precision_test.sh # 精度验证一键脚本
├── build.sh                  # 构建入口
├── CMakeLists.txt             # 构建配置
└── README.md
```

## 4. 编译命令

一键构建（推荐）：

```bash
./build.sh            # 仅编译 Host 侧动态库
./build.sh kernel     # 同时编译 Kernel 侧目标文件
./build.sh clean     # 清理 build/ 目录
```

手动 cmake 构建：

```bash
mkdir build && cd build
cmake ..
make -j$(nproc) add_custom_host    # Host 侧
make -j$(nproc) add_custom_kernel  # Kernel 侧（需 ccec 可用）
```

构建产物：

- `build/lib/libadd_custom_host.so`：Host 侧动态库，包含 tiling 函数与
  shape 推导，供 ATC 加载。
- `build/kernel/add_custom.o`：Kernel 侧目标文件，ATC 打包 `.om` 时自动链接。

## 5. 验证方法

### 5.1 环境自检

```bash
./scripts/check_env.sh
```

### 5.2 测试数据生成与离线精度比对（无需 NPU）

```bash
./scripts/run_precision_test.sh 8 256   # 参数为 [N2, N1]，默认 8 256
```

脚本会生成 `test_data/x.dat`、`y.dat`、`z_ref.dat`（raw float16，ND 布局），
并在 `z.dat` 存在时自动比对。也可手动运行精度比对程序：

```bash
g++ -O2 -std=c++17 -o precision_check scripts/precision_check.cpp
./precision_check test_data/x.dat test_data/y.dat \
    test_data/z.dat test_data/z_ref.dat 8 256
```

### 5.3 NPU 上在线验证（完整流程）

1. 用 ATC 将 Host 侧动态库与 Kernel 目标文件打包为 `.om` 模型：

   ```bash
   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   atc --model=add_custom --framework=1 \
       --output=add_custom --soc_version=Ascend310B \
       --opp_data_path=build
   ```

   （`--opp_data_path` 指向包含 `libadd_custom_host.so` 与 `add_custom.o` 的目录，
   具体参数以所用 CANN 版本的 ATC 文档为准。）

2. 通过 ACL / MSXIT 等推理入口加载 `.om`，输入随机 float16 的 `x`、`y`，
   将输出保存为 `test_data/z.dat`。

3. 重跑 `./scripts/run_precision_test.sh` 完成精度比对；
   判定标准：全部元素满足 `|z - z_ref| <= 1e-2 + 1e-2 * |z_ref|` 即通过。

### 5.4 常见问题

- `ASCEND_TOOLKIT_HOME is not set`：未 source CANN 环境脚本，先执行
  `source <安装路径>/ascend-toolkit/set_env.sh`。
- `ccec not found`：CANN 工具套件安装不完整，或缺少 Ascend C 编译组件。
- 精度比对失败：确认输入 shape 一致、数据文件以 raw float16（2 字节/元素）
  写入，且 `z.dat` 由本算子实际推理产出。