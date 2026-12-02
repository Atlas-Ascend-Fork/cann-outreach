# add_custom 算子工程

## 1. 算子功能

`add_custom` 对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`：

```
z = x + y
```

- 输入：`x`、`y`，均为 2 维张量，Shape 形如 `[N2, N1]`
- 输出：`z`，Shape 与 `x` 相同
- 数据类型：`float16`（half）
- 数据格式：`ND`
- 实现方式：Host 侧完成 tiling 计算（按 24 个 AI Core 分块、每核内 8 个分片循环处理），Kernel 侧采用双缓冲（double buffer）的 CopyIn → Compute → CopyOut 流水结构，使用 `Add` 向量指令完成加法

## 2. 适用环境

- 硬件：华为昇腾 AI 处理器（如 Ascend910B、Ascend310P 等，通过 SoC 型号参数指定）
- 软件：CANN toolkit（含 `msopgen`、昇腾 C++ 编译工具链），已通过 `set_env.sh`/`ascendc_env_setup` 配置好环境变量
- Python 3（仅验证脚本需要，依赖 `numpy`）

## 3. 工程结构

```
add_custom/
├── op_host/
│   ├── add_custom.cpp          # Host 侧：算子注册、shape/dtype 推导、tiling 计算
│   └── add_custom_tiling.h     # tiling 数据结构定义
├── op_kernel/
│   └── add_custom.cpp          # Kernel 侧：AI Core 上的加法实现
├── scripts/
│   ├── gen_data.py             # 生成输入数据 x.bin / y.bin
│   ├── verify_result.py        # 对比算子输出 z.bin 与 numpy 参考结果
│   └── run_verify.sh           # 一键验证脚本
├── build.sh                    # 构建入口
├── CMakeLists.txt              # 构建配置
└── README.md
```

## 4. 编译命令

在已配置 CANN 环境的昇腾服务器上执行：

```bash
cd add_custom
chmod +x build.sh
./build.sh Ascend910B        # SoC 型号按实际硬件修改，如 Ascend310P
```

构建产物输出至 `build_out/` 目录。

## 5. 验证方法

1. 生成输入数据（形状默认 `[8, 128]`，可用 `python3 scripts/gen_data.py N2 N1` 指定）：

   ```bash
   python3 scripts/gen_data.py 8 128
   ```

2. 在 CANN 环境下使用 `msopst`/自定义 acl 单元测试工程调用 `add_custom` 算子执行推理，将输出张量保存为 `z.bin`（参考 CANN 文档中的算子执行流程：acl 初始化 → 加载算子 → 设置输入 → 执行 → 保存输出）。

3. 校验输出结果：

   ```bash
   python3 scripts/verify_result.py z.bin
   ```

   输出 `[PASS]` 即表示算子计算结果与 numpy 参考结果一致。

   也可使用一键脚本串联以上流程：

   ```bash
   ./scripts/run_verify.sh
   ```
