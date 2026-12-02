# add_custom 算子

基于 Ascend C（昇腾 C++ 算子编程语言）实现的逐元素加法自定义算子。

## 算子功能

对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`，数学公式：

```
z = x + y
```

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom` |
| 输入 | `x`（float16）、`y`（float16） |
| 输出 | `z`（float16） |
| Shape | 2 维，如 `[N2, N1]` |
| 数据格式 | ND |
| 支持芯片 | Ascend 910 / 910B（可通过 build.sh 参数切换） |

## 目录结构

```
add_custom/
├── op_host/                # Host 侧实现
│   ├── add_custom.cpp          # OpDef 注册、形状推导（InferShape）、Tiling 计算函数
│   └── add_custom_tiling.h     # Tiling 结构体定义
├── op_kernel/              # Kernel 侧实现（Ascend C）
│   └── add_custom.cpp          # KernelAdd 类：Init / Process（CopyIn → Compute → CopyOut）
├── scripts/                # 辅助脚本与验证脚本
│   ├── gen_data.py             # 生成输入数据 x.bin / y.bin
│   ├── verify_result.py        # 输出 z.bin 与 numpy 期望结果比对
│   └── test_add_custom.py      # 端到端验证入口脚本
├── build.sh                # 构建入口
├── CMakeLists.txt          # 构建配置
└── README.md
```

## 适用环境

- 已安装 CANN Toolkit（`latest` 版本）与对应昇腾芯片驱动固件。
- 已配置环境变量：`source /usr/local/Ascend/ascend-toolkit/set_env.sh`。
- Python 3.7+（验证脚本需要 `numpy`）。
- CMake 3.5.1+、GCC（支持 C++14）。

## 编译命令

```bash
cd add_custom
chmod +x build.sh
./build.sh                  # 默认目标芯片 ascend910b
# 或指定芯片型号：./build.sh ascend310p
```

构建产物位于 `build/` 目录，包含 Host 侧算子库 `libadd_custom.so` 及 Kernel 二进制。

## 验证方法

1. **生成测试数据**（float16，2 维 `[N2, N1]`）：

   ```bash
   python3 scripts/gen_data.py --shape 8,2048 --dir ./input
   ```

2. **部署并执行算子**：将编译产物 `libadd_custom.so` 按所用环境的自定义算子部署方式加载
   （通过 PyACL 的 `acl.op` 接口或 CANN 算子仓库注册方式调用 `add_custom`，输入 `x.bin`、`y.bin`，
   输出写为 `z.bin`）。也可以直接运行：

   ```bash
   python3 scripts/test_add_custom.py --shape 8,2048 --so-path ./build/libadd_custom.so
   ```

3. **结果校验**（将算子输出 `z.bin` 与 numpy 期望结果 `x + y` 比对，容差默认 rtol/atol = 1e-3）：

   ```bash
   python3 scripts/verify_result.py --shape 8,2048 --dir ./input
   ```

   输出 `PASS` 表示算子计算正确。

## 实现说明

- **Kernel 侧**：采用典型三段流水（`CopyIn → Compute → CopyOut`），使用 double buffer
  （`BUFFER_NUM = 2`）隐藏数据搬运时延；核心计算调用矢量加法接口 `Add(zLocal, xLocal, yLocal, tileLength)`。
- **Host 侧**：`TilingFunc` 根据输入 shape 计算元素总数 `totalLength` 与循环次数 `tileNum`，
  通过 `AddCustomTilingData` 传递给 Kernel；`InferShapeFunc` 将输出 shape 设为与输入一致。
- 说明：当前实现假设每个分片长度可被 `tileNum * BUFFER_NUM` 整除，建议测试 shape 规模
  （如 `8×2048`）满足该条件；非整除规模需在 Kernel 中增加尾块 mask 处理。
