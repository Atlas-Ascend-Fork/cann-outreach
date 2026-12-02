# add_custom 算子

基于 Ascend C 编程语言实现的逐元素相加自定义算子，对两个输入张量执行加法运算。

## 算子功能

对两个输入张量 x、y 执行逐元素加法，返回结果张量 z，数学公式为：

```
z = x + y
```

- **输入**：`x`（REQUIRED）、`y`（REQUIRED）
- **输出**：`z`（REQUIRED）
- **Shape**：2 维，如 `[N2, N1]`（x、y、z 三个张量 shape 一致）
- **数据类型**：`float16`
- **数据格式**：`ND`

## 适用环境

- 硬件：搭载昇腾 AI 处理器的服务器（Ascend 910B / 910 / 310P 系列）
- 软件：CANN Toolkit 7.0 及以上版本（含 `aoc` 编译器与算子开发头文件）
- 操作系统：Linux（x86_64 或 aarch64）
- Python：3.7+（仅验证脚本需要，需安装 numpy）

## 工程目录

```
add_custom/
├── build.sh                 # 构建入口脚本
├── CMakeLists.txt           # Host 侧构建配置
├── README.md                # 本说明文档
├── op_host/
│   ├── add_custom.cpp       # Host 侧算子注册与 tiling 实现
│   └── add_custom_tiling.h  # tiling 数据结构定义
├── op_kernel/
│   └── add_custom.cpp       # Kernel 侧 Ascend C 实现
└── scripts/
    ├── gen_data.py          # 测试数据生成脚本
    ├── verify_result.py     # 结果验证脚本
    └── run_add_custom.sh    # 一键验证脚本
```

## 编译命令

```bash
cd add_custom
bash build.sh Ascend910B1 install
```

- 第一个参数为 SoC 型号：`Ascend910B1` / `Ascend910` / `Ascend310P3` 等，默认 `Ascend910B1`
- 第二个参数为构建目标：`build` / `install` / `clean`，默认 `install`
- 构建产物位于 `build/out/` 目录（Host 侧动态库与 Kernel 侧 `.o` 文件）

依赖环境变量：如 CANN 未安装在默认路径 `/usr/local/Ascend/ascend-toolkit/latest`，请先设置：

```bash
export ASCEND_HOME_PATH=/path/to/ascend-toolkit/latest
```

## 验证方法

测试与验证脚本统一位于 `scripts/` 目录：

1. **生成测试数据**（随机生成 shape 为 `[8, 8192]` 的 float16 输入 x、y）：

   ```bash
   python3 scripts/gen_data.py "8,8192" build/data
   ```

2. **运行算子**：在装有 CANN 与 NPU 驱动的环境上，通过 acl 单算子调用方式执行算子（可参考 CANN Samples 中 `add_custom` 示例的 `main.cpp` 调用框架），将输出写入 `build/data/z.bin`。

3. **验证结果**（对比 `z` 与 `x + y`）：

   ```bash
   python3 scripts/verify_result.py build/data "8,8192"
   ```

   验证通过时输出 `[INFO] 验证通过：z 与 x + y 完全一致`。

也可使用一键脚本（含数据生成与结果校验）：

```bash
bash scripts/run_add_custom.sh Ascend910B1
```

## 实现说明

- **Kernel 侧**（`op_kernel/add_custom.cpp`）：采用 `KernelAdd` 类实现，通过 `CopyIn → Compute → CopyOut` 三阶段流水处理，使用 double buffer（`BUFFER_NUM = 2`）隐藏数据搬运时延，核心计算调用矢量算子 `Add` 完成 float16 逐元素加法。
- **Host 侧**（`op_host/add_custom.cpp`）：完成输入输出规格（dtype/shape/format）注册与 tiling 计算。tiling 策略按 AI Core 数量切分数据，为每个核计算 `totalLength` 与核内循环次数 `tileNum`，并通过 `SetTilingKey` 下发分支标记。
