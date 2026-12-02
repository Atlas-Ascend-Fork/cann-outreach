# add_custom 算子（Ascend C）

## 1. 算子功能

`add_custom` 算子使用 **Ascend C** 编程语言实现，对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`：

```
z = x + y
```

| 属性 | 说明 |
| ---- | ---- |
| 算子名称 | add_custom |
| 算子类型（OpType） | AddCustom |
| 输入 | x（float16, ND）、y（float16, ND） |
| 输出 | z（float16, ND），与输入同 Shape |
| Shape | 二维 [N2, N1]（兼容任意维 ND） |
| 数据类型 | float16 |
| 数据格式 | ND |
| 实现方式 | 多核并行 + 单核多 tile 切分 + Double Buffer 流水 |

## 2. 目录结构

```
add_custom/
├── op_host/                  # Host 侧实现
│   ├── add_custom.cpp        # 算子注册、Shape/类型推导、Tiling 切分
│   └── add_custom_tiling.h   # Tiling 数据结构（Host/Kernel 共用）
├── op_kernel/                # Kernel 侧实现
│   └── add_custom.cpp        # Ascend C kernel：CopyIn->Compute->CopyOut
├── scripts/                  # 辅助脚本与测试验证脚本
│   ├── gen_data.py           # 生成测试数据 x.bin / y.bin / golden.bin
│   ├── add_custom_acl.py     # pyACL 端到端执行脚本
│   ├── verify_result.py      # 结果比对脚本
│   └── run_add_custom.sh     # 端到端验证编排脚本
├── build.sh                  # 构建入口
├── CMakeLists.txt            # 构建配置
└── README.md                 # 本文件
```

## 3. 适用环境

| 项目 | 要求 |
| ---- | ---- |
| 硬件 | Atlas 系列 AI 服务器/开发板（如 Atlas 800T A2、Atlas 200I A2 等，SoC 版本如 ascend910b / ascend310b） |
| CANN 版本 | CANN Toolkit 7.0 及以上（含 Ascend C 编译工具链） |
| 操作系统 | Linux（aarch64/x86_64 均可） |
| 依赖 | CMake >= 3.16、GCC（C++17）、Python 3.7+、numpy、pyACL |

环境变量：确保已安装 CANN Toolkit，默认路径 `/usr/local/Ascend/ascend-toolkit/latest`；若路径不同，请 `export ASCEND_CANN_PACKAGE_PATH=<你的CANN路径>`。

## 4. 编译命令

```bash
# 默认按 ascend910b 编译
bash build.sh

# 指定 SoC 版本
bash build.sh ascend910b
```

产物输出于 `build_out/` 目录：

- `libadd_custom.so` —— Host 侧算子原型与 Tiling 库；
- `libadd_custom_kernel.so` —— Kernel 侧 AI Core 算子库。

也可手工构建：

```bash
mkdir -p build_out && cd build_out
cmake .. -DCMAKE_BUILD_TYPE=Release -DSOC_VERSION=ascend910b
make -j$(nproc)
```

## 5. 部署与验证方法

### 5.1 部署自定义算子包

将编译产物安装到 CANN 的自定义算子 vendor 目录（`CMakeLists.txt` 中已配置 install 目标）：

```bash
cd build_out && make install
```

或手工拷贝：

```bash
V=$ASCEND_CANN_PACKAGE_PATH/opp/vendors/add_custom
cp build_out/libadd_custom.so         $V/op_impl/cpu/aicpu/kernel/
cp build_out/libadd_custom_kernel.so  $V/op_impl/ai_core/tbe/kernel/
```

### 5.2 一键验证

```bash
bash scripts/run_add_custom.sh ascend910b 8 128
```

该脚本依次执行：构建算子 → 生成测试数据 → pyACL 执行算子 → 结果比对。

### 5.3 分步验证

```bash
# 1. 生成测试数据（shape 可通过 --shape N2 N1 修改）
python3 scripts/gen_data.py --shape 8 128 --out-dir scripts/data

# 2. 执行算子（在 Atlas 环境中）
python3 scripts/add_custom_acl.py --data-dir scripts/data --shape 8 128

# 3. 比对结果
python3 scripts/verify_result.py \
    --actual scripts/data/z.bin \
    --golden scripts/data/golden.bin
```

比对通过时输出 `[PASS]`，退出码为 0；否则输出 `[FAIL]` 与最大误差，退出码为 1。

## 6. Tiling 策略说明

- 每个 AI Core 处理约 8 个 tile，tile 长度按 32B（16 个 float16 元素）对齐；
- 全局最后一个 tile 的实际长度按元素总数自动计算余量；
- Kernel 侧使用 `TQue` Double Buffer（深度 2）形成 `CopyIn -> Compute -> CopyOut` 流水，提高搬运与计算的重叠度。
