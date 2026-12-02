# add_custom 算子（Ascend C）

## 一、算子功能

`add_custom` 算子对两个输入张量执行逐元素加法：

```
z = x + y
```

| 项目 | 说明 |
| --- | --- |
| 输入 | `x`、`y`，二维张量，shape 形如 `[N2, N1]`，数据类型 `float16`，数据格式 `ND` |
| 输出 | `z`，与输入同 shape、同类型，数据类型 `float16`，数据格式 `ND` |
| 实现 | 基于 Ascend C 编程语言，Kernel 侧采用 CopyIn–Compute–CopyOut 三级流水 + 双缓冲（double buffer） |

## 二、适用环境

- 硬件：昇腾 AI 处理器（Atlas 系列，支持 Ascend C 的 AI Core，如 Atlas 200/300/500 推理与训练产品）
- 软件栈：已安装 CANN Toolkit（ascend-toolkit，建议最新版本），并配置 `ASCEND_CANN_PACKAGE_PATH` 环境变量或使用默认安装路径 `/usr/local/Ascend/ascend-toolkit/latest`
- 操作系统：Linux（aarch64/x86_64 均可）
- Python 3（仅 `scripts/` 下的数据生成与比对脚本需要，附带 numpy）

## 三、工程目录结构

```
add_custom/
├── op_host/
│   ├── add_custom.cpp            # Host 侧：算子注册、shape 推导、tiling
│   ├── add_custom_tiling.h       # Host/Kernel 共享的 tiling 数据结构
│   └── CMakeLists.txt
├── op_kernel/
│   ├── add_custom_kernel.cpp     # Kernel 侧：Ascend C 实现
│   └── CMakeLists.txt
├── scripts/
│   ├── gen_data.py               # 生成测试数据与 numpy golden 数据
│   ├── verify_result.py          # 结果比对脚本
│   └── run_test.sh               # 端到端验证辅助脚本
├── build.sh                      # 构建入口
├── CMakeLists.txt                # 构建配置
└── README.md
```

## 四、编译命令

在工程根目录执行：

```bash
# 方式一：使用默认 CANN 安装路径
bash build.sh

# 方式二：显式指定 CANN 包路径
bash build.sh /usr/local/Ascend/ascend-toolkit/latest
```

编译产物位于 `build/` 目录（Host 侧动态库等）。若需清理，直接删除 `build/` 目录即可。

## 五、验证方法

1. **生成测试数据**（`scripts/` 目录下自动生成 `input_x.npy`、`input_y.npy`、`golden_z.npy`）：

   ```bash
   python3 scripts/gen_data.py
   ```

2. **编译算子**：

   ```bash
   bash build.sh
   ```

3. **执行算子**：在已安装 CANN Toolkit 的昇腾环境中，参照 CANN 包内自定义算子样例的执行框架，加载算子并用第 1 步生成的 `input_x.npy`、`input_y.npy` 作为输入运行，将输出保存为 `actual_z.npy`。

4. **比对结果**：

   ```bash
   python3 scripts/verify_result.py actual_z.npy
   ```

   输出 `[PASS] z = x + y verified.` 即表示算子计算正确。

## 六、实现要点

- **Host 侧**（`op_host/add_custom.cpp`）：
  - 注册输入 `x`、`y` 与输出 `z`（float16 / ND）；
  - shape 推导：`z` 与 `x` 同形；
  - tiling：计算元素总数 `totalLength`，与分片数 `tileNum` 一起写入 TilingData，Kernel 启动维度为 8 个 AI Core。
- **Kernel 侧**（`op_kernel/add_custom_kernel.cpp`）：
  - 每个 AI Core 处理 `totalLength / 核数` 个元素，内部按 `tileNum` 分片；
  - 使用 `TPipe` 双缓冲队列，`DataCopy` 搬入 → `Add` 向量指令计算 → `DataCopy` 搬出，三级流水并行。
