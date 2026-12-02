# add_custom 算子

基于 **Ascend C** 编程语言实现的逐元素加法自定义算子。

## 算子功能

对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`，数学公式为：

```
z = x + y
```

| 属性 | 说明 |
| ---- | ---- |
| 算子名称 | `add_custom` |
| 输入 | `x`：float16 张量；`y`：float16 张量 |
| 输出 | `z`：float16 张量，`z = x + y` |
| Shape | 2 维，`[N2, N1]`，x、y 必须同形 |
| 数据类型 | float16（half） |
| 数据格式 | ND |

## 目录结构

```
add_custom/
├── op_host/
│   ├── add_custom.cpp          # Host 侧：算子原型注册、shape 推导、tiling 计算
│   └── add_custom_tiling.h     # tiling 数据结构定义
├── op_kernel/
│   └── add_custom.cpp          # Kernel 侧：Ascend C 设备侧实现（双缓冲流水线）
├── scripts/
│   ├── gen_data.py             # 测试数据生成脚本（numpy float16）
│   ├── verify_result.py        # 结果校验脚本（与 golden 逐元素比较）
│   └── run_verify.sh           # 一键验证脚本：生成数据 -> 执行 -> 校验
├── build.sh                    # 构建入口
├── CMakeLists.txt              # 构建配置
└── README.md
```

## 适用环境

- 硬件：Atlas A2 / Atlas 800T A2 等搭载 Ascend 910B 系列芯片的服务器（可在 `CMakeLists.txt`/`build.sh` 中通过 `SOC_VERSION` 调整为其他型号）
- 软件栈：CANN Toolkit **7.0 及以上**版本（CMake 编译依赖其内置的 ASCEND 语言与 `add_kernel` 支持）
- 操作系统：Linux（如 Ubuntu 20.04/22.04、openEuler 等）
- Python 3.7+，并安装 `numpy`（仅测试脚本需要）

## 编译命令

```bash
# 默认使用 /usr/local/Ascend/ascend-toolkit/latest 与 ascend910b
bash build.sh

# 显式指定 CANN 安装路径与目标芯片型号
bash build.sh /usr/local/Ascend/ascend-toolkit/latest ascend910b
```

构建产物输出至 `build_out/` 目录（Host 侧动态库与算子 Kernel 二进制）。

## 验证方法

1. **生成测试数据**（默认 shape `[4, 256]`，可通过 `--shape N2 N1` 自定义）：

   ```bash
   python3 scripts/gen_data.py --out build_out/data --shape 4 256
   ```

2. **执行算子**：在已完成编译并部署算子的昇腾环境中，通过自定义算子调用流程（如 ACL 推理流程或 msopst 工具）加载算子执行，输入为：

   - `build_out/data/input_0.bin`（x）
   - `build_out/data/input_1.bin`（y）

   将算子输出保存为 `build_out/data/output.bin`。

3. **结果校验**：

   ```bash
   python3 scripts/verify_result.py --output build_out/data/output.bin --golden build_out/data/golden.bin
   ```

   或使用一键脚本（自动完成第 1、3 步，并在算子输出存在时执行校验）：

   ```bash
   bash scripts/run_verify.sh 4 256
   ```

   校验通过（逐元素误差不超过容差 1e-2）时输出 `verify PASSED`。

## 实现说明

- Host 侧对 x、y 做 2 维同形校验后推导 z 的 shape；tiling 按对齐块（128 个元素）切分数据，传递 `totalLength`、`tileLength`、`tailLength` 三个字段。
- Kernel 侧采用 `TPipe` + 双缓冲（`BUFFER_NUM = 2`）流水线：`CopyIn -> Compute -> CopyOut` 三级流水；完整块使用 `DataCopy` 搬运并调用向量加法指令 `Add`，非对齐尾块使用 `DataCopyPad` 处理，因此支持任意 `[N2, N1]` shape。
